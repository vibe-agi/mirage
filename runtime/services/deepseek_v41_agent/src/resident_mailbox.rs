//! Nonblocking output: bounded data plus a separately reserved terminal.
use crate::engine::JobEvent;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio::sync::{Notify, OwnedSemaphorePermit};

// One Token event per generated token: 16384 events ride out about 3 minutes
// of a stalled client at 85 tok/s (256 cancelled a turn after about 3 s).
// The byte bound stays above 16384 fixed-size events.
pub const DATA_EVENTS: usize = 16384;
pub const DATA_BYTES: usize = 2 << 20;
pub const TERMINAL_BYTES: usize = 64 << 10;
struct State {
    data: VecDeque<(JobEvent, usize)>,
    bytes: usize,
    terminal: Option<JobEvent>,
    finished: bool,
    cancelled: bool,
    dropped: bool,
}
struct Shared {
    state: Mutex<State>,
    readable: Notify,
    actor: Arc<Notify>,
}
pub(crate) struct Sender(Arc<Shared>);
pub struct Receiver {
    shared: Arc<Shared>,
    permit: Option<Arc<OwnedSemaphorePermit>>,
}
pub(crate) fn channel(permit: Arc<OwnedSemaphorePermit>, actor: Arc<Notify>) -> (Sender, Receiver) {
    let shared = Arc::new(Shared {
        state: Mutex::new(State {
            data: VecDeque::new(),
            bytes: 0,
            terminal: None,
            finished: false,
            cancelled: false,
            dropped: false,
        }),
        readable: Notify::new(),
        actor,
    });
    (
        Sender(shared.clone()),
        Receiver {
            shared,
            permit: Some(permit),
        },
    )
}
// Charge fixed event storage and every variable payload. Serialization writes
// only a counter, so oversized diagnostic values cannot allocate a second copy.
fn payload(event: &JobEvent) -> usize {
    struct Counter(usize);
    impl std::io::Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.saturating_add(bytes.len());
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let variable = match event {
        JobEvent::Failed(message) => message.len(),
        JobEvent::Finished {
            stats: Some(stats), ..
        } => {
            let mut count = Counter(0);
            let _ = serde_json::to_writer(&mut count, stats);
            count.0
        }
        _ => 0,
    };
    std::mem::size_of::<JobEvent>().saturating_add(variable)
}
impl Sender {
    pub(crate) fn send(&self, event: JobEvent) -> bool {
        let bytes = payload(&event);
        let mut state = self.0.state.lock().expect("mailbox");
        if state.cancelled || state.finished || state.dropped {
            return false;
        }
        if state.data.len() == DATA_EVENTS || bytes > DATA_BYTES - state.bytes {
            state.cancelled = true;
            drop(state);
            self.0.actor.notify_one();
            return false;
        }
        state.bytes += bytes;
        state.data.push_back((event, bytes));
        drop(state);
        self.0.readable.notify_one();
        true
    }
    pub(crate) fn cancelled(&self) -> bool {
        self.0.state.lock().expect("mailbox").cancelled
    }
    pub(crate) fn finish(&self, event: JobEvent) {
        let event = if payload(&event) > TERMINAL_BYTES {
            JobEvent::Failed("terminal exceeds output bound".into())
        } else {
            event
        };
        let mut state = self.0.state.lock().expect("mailbox");
        if state.finished {
            return;
        }
        state.finished = true;
        if !state.dropped {
            state.terminal = Some(event);
        }
        drop(state);
        self.0.readable.notify_one();
    }
}
impl Receiver {
    pub async fn recv(&mut self) -> Option<JobEvent> {
        loop {
            let notified = self.shared.readable.notified();
            {
                let mut state = self.shared.state.lock().expect("mailbox");
                if let Some((event, bytes)) = state.data.pop_front() {
                    state.bytes -= bytes;
                    return Some(event);
                }
                if state.finished {
                    self.permit.take();
                    return state.terminal.take();
                }
            }
            notified.await;
        }
    }
}
impl Drop for Receiver {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock().expect("mailbox");
        state.dropped = true;
        state.cancelled = true;
        state.data.clear();
        state.bytes = 0;
        state.terminal = None;
        drop(state);
        self.shared.actor.notify_one();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::Semaphore;
    #[tokio::test]
    async fn resident_mailbox_bytes_and_reserved_terminal() {
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = Arc::new(semaphore.clone().try_acquire_owned().unwrap());
        let (sender, mut receiver) = channel(permit, Arc::new(Notify::new()));
        assert!(sender.send(JobEvent::Failed(
            "x".repeat(DATA_BYTES - std::mem::size_of::<JobEvent>())
        )));
        assert!(!sender.send(JobEvent::Token(2)));
        sender.finish(JobEvent::Failed("authoritative cancellation".into()));
        assert!(receiver.recv().await.is_some());
        assert_eq!(semaphore.available_permits(), 0);
        assert_eq!(
            receiver.recv().await,
            Some(JobEvent::Failed("authoritative cancellation".into()))
        );
        assert_eq!(semaphore.available_permits(), 1);
        assert_eq!(receiver.recv().await, None);
    }
}
