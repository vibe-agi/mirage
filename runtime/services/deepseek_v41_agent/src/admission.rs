//! Bounded request, aggregate byte, and heavy-work ownership for preprocessing.
use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use crate::engine::SubmitError;

pub struct PreprocessBudget {
    requests: Arc<Semaphore>,
    heavy: Arc<Semaphore>,
    bytes: AtomicUsize,
    max_bytes: usize,
    max_requests: usize,
}

impl PreprocessBudget {
    pub fn new(max_requests: usize, max_bytes: usize, max_heavy: usize) -> Arc<Self> {
        assert!(max_requests > 0 && max_bytes > 0 && max_heavy > 0);
        Arc::new(Self {
            requests: Arc::new(Semaphore::new(max_requests)),
            heavy: Arc::new(Semaphore::new(max_heavy)),
            bytes: AtomicUsize::new(0), max_bytes, max_requests,
        })
    }

    pub fn try_enter(self: &Arc<Self>) -> Result<PreprocessLease, SubmitError> {
        let request = self.requests.clone().try_acquire_owned().map_err(|_| self.full())?;
        Ok(PreprocessLease { budget: self.clone(), _request: request, bytes: 0 })
    }

    fn full(&self) -> SubmitError { SubmitError::QueueFull { depth: self.max_requests } }
}

/// Owns one request and its cumulative charge (constant space, even for tiny
/// chunks). Move into blocking work, or share via Arc: only the final owner
/// releases the request and bytes.
pub struct PreprocessLease {
    budget: Arc<PreprocessBudget>,
    _request: OwnedSemaphorePermit,
    bytes: usize,
}

impl PreprocessLease {
    pub fn try_charge(&mut self, bytes: usize) -> Result<(), SubmitError> {
        self.budget.bytes.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |used| {
            used.checked_add(bytes).filter(|&total| total <= self.budget.max_bytes)
        }).map_err(|_| self.budget.full())?;
        self.bytes += bytes;
        Ok(())
    }

    pub async fn acquire_heavy(&self) -> Result<OwnedSemaphorePermit, SubmitError> {
        self.budget.heavy.clone().acquire_owned().await.map_err(|_| self.budget.full())
    }
}

impl Drop for PreprocessLease {
    fn drop(&mut self) { self.budget.bytes.fetch_sub(self.bytes, Ordering::SeqCst); }
}
