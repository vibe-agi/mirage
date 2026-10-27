#pragma once

#include "pipeline_serving.hpp"
#include "../../deepseek_v4/v4_session_state.hpp"
#include "../../../src/sha256.hpp"
#include <limits>

namespace mirage::experiments::deepseek_v41::serve {
// Logical bank policy stays in SessionStates. This decorator owns only the
// lane transaction sequence and fail-stop state; generations come from the
// runtime. All borrowed objects and callbacks must outlive the decorator.
class PipelineStates final {
 public:
  using Local = mirage::experiments::deepseek_v4_state::SessionStates;
  using Kind = mirage::experiments::deepseek_v4_state::CheckpointKind;
  using Snapshot = tp2_serving::ReplicaStateSnapshot;
  // `world`: the stage's TP world (2: TP2 x PP2 with its four banks; 4: a TP4
  // stage, module A2, with the group's admitted bank count, 1..4).
  PipelineStates(Local& local, std::function<Snapshot(std::size_t)> snapshot,
                 std::function<void()> abort, std::uint32_t rank, PipelineLink* link = nullptr,
                 std::uint32_t world = 2)
      : local_(local), snapshot_(std::move(snapshot)), abort_(std::move(abort)), rank_(rank), link_(link) {
    require(local.resident() && snapshot_ && abort_ && (world==2 || world==pipeline_wire_max_tp_world) && rank<world &&
            (world==2 ? local.slot_count()==4 : local.slot_count()>=1 && local.slot_count()<=4),
            "pipeline requires four actual resident banks (TP4 stage: one to four)");
    for(std::size_t i=0;i<local.slot_count();++i) require(this->snapshot(i).max_positions==pipeline_history_positions,
                                       "pipeline bank capacity differs");
  }
  Snapshot snapshot(std::size_t slot) const {
    available(); auto s=snapshot_(slot);
    require(s.generation==local_.generation(slot) && s.max_positions==local_.capacity(slot),
            "pipeline actual bank differs"); return s;
  }
  PipelineKey next_key() { return key(active()); }
  PipelineProducerHooks producer_hooks() {
    require(link_!=nullptr,"pipeline producer link missing");
    return {[this]{return next_key();},[this](const auto& c){completed(c);}};
  }
  // Canonical BE words with a version/domain tag. Physical allocation sizes,
  // stage IDs, TP lane IDs and pending leader-only policy hints are excluded.
  pipeline_wire::Digest digest() const {
    available(); mirage::detail::Sha256 hash;
    const auto word=[&](std::uint64_t value) {
      std::array<std::byte,8> bytes{};
      for(std::size_t i=0;i<8;++i) bytes[7-i]=std::byte((value>>(i*8))&255);
      hash.update(bytes.data(),bytes.size());
    };
    // Bank count: four for TP2 x PP2 (the digest bytes are unchanged there).
    word(0x5049504542414e4bULL); word(1); word(active()); word(local_.slot_count());
    for(std::size_t i=0;i<local_.slot_count();++i) {
      const auto s=snapshot(i); word(s.generation); word(s.position); word(s.max_positions); word(local_.lost(i));
      const auto positions=local_.checkpoints(i); const auto kinds=local_.checkpoint_kinds(i);
      require(positions.size()==kinds.size(),"pipeline checkpoint inventory differs");
      word(positions.size());
      for(std::size_t j=0;j<positions.size();++j) {word(positions[j]);word(static_cast<std::uint64_t>(kinds[j]));}
    }
    return hash.finish();
  }
  PipelineCompletion completion(PipelineKey request,std::int64_t token) const {
    return {request,snapshot(request.slot).position,token,digest()};
  }
  void completed(const PipelineCompletion& c) {
    try {
      available(); require(link_!=nullptr && c.key.tp_rank==rank_ && c.key.transaction==sequence_ &&
        c.key.slot==active() && c.final_position==snapshot(active()).position &&
        c.key==link_->last_completion().key && c.token==link_->last_completion().token &&
        c.bank_digest==link_->last_completion().bank_digest && c.bank_digest==digest(),
        "pipeline completed inventory differs");
    } catch(...) {abort();throw;}
  }
  void abort() noexcept {
    if(failed_) return;
    failed_=true; if(link_) link_->abort(); try {abort_();} catch(...) {}
  }
  bool poisoned() const noexcept {return failed_;}
  // Consumer entry: PipelineWorker has authenticated/agreed the request and
  // validates its transaction. The same concrete mutators run on both stages.
  void apply(const PipelineMutation& m) {
    try {
      available(); const auto s=snapshot(m.key.slot);
      require(m.key.tp_rank==rank_ && m.key.generation==s.generation && m.key.position==s.position,
              "pipeline mutation bank differs");
      switch(m.operation) {
        case Operation::select: local_.select(m.key.slot); break;
        case Operation::reset: local_.reset(m.key.slot,m.full_reset); break;
        case Operation::fork: local_.fork(m.key.slot,m.source_slot,m.checkpoint_position); break;
        case Operation::restore:
          require(m.key.slot==active(),"pipeline restore active differs"); local_.restore(m.checkpoint_position); break;
        case Operation::checkpoint:
          require(m.key.slot==active() && m.checkpoint_kind<=2,"pipeline checkpoint differs");
          local_.checkpoint(static_cast<Kind>(m.checkpoint_kind)); break;
        default: throw std::runtime_error("pipeline state operation differs");
      }
    } catch(...) {abort();throw;}
  }
  void select(std::size_t s) {mutate(Operation::select,s);}
  void reset(std::size_t s,bool full) {mutate(Operation::reset,s,0,0,Kind::periodic,full);}
  void fork(std::size_t t,std::size_t s,std::uint64_t p) {mutate(Operation::fork,t,s,p);}
  void restore(std::uint64_t p) {mutate(Operation::restore,active(),0,p);}
  void checkpoint(Kind k) {mutate(Operation::checkpoint,active(),0,0,k);}
  std::size_t active() const {available(); return local_.active();}
  std::size_t slot_count() const noexcept {return local_.slot_count();}
  std::uint64_t capacity(std::size_t s) const {return local_.capacity(s);}
  bool lost(std::size_t s) const {return failed_ || local_.lost(s);}
  bool exact_rollback() const noexcept {return local_.exact_rollback();}
  std::uint64_t best(std::size_t s,std::uint64_t p) const {available();return local_.best(s,p);}
  auto wanted(std::uint64_t p) const {available();return local_.wanted(p);}
  auto next_boundary(std::uint64_t from,std::uint64_t to) const {available();return local_.next_boundary(from,to);}
  void hint(std::size_t s,std::uint64_t p,Kind k) {available();local_.hint(s,p,k);}
  auto checkpoint_limit(std::size_t s) const {return local_.checkpoint_limit(s);}
  auto checkpoint_bytes() const noexcept {return local_.checkpoint_bytes();}
  auto aux_bytes() const noexcept {return local_.aux_bytes();}
  auto scratch_bytes() const noexcept {return local_.scratch_bytes();}
  auto interval() const noexcept {return local_.interval();}
 private:
  static void require(bool ok,const char* why) {if(!ok) throw std::runtime_error(why);}
  void available() const {require(!failed_,"pipeline banks poisoned");}
  PipelineKey key(std::size_t slot) {
    available(); require(sequence_!=std::numeric_limits<std::uint64_t>::max(),"pipeline transaction exhausted");
    const auto s=snapshot(slot); return {++sequence_,s.generation,s.position,static_cast<std::uint32_t>(slot),rank_};
  }
  void mutate(Operation operation,std::size_t slot,std::size_t source=0,std::uint64_t position=0,
              Kind kind=Kind::periodic,bool full=false) {
    try {
      available(); require(link_!=nullptr,"pipeline mutation requires producer link");
      PipelineMutation m{operation,key(slot),static_cast<std::uint32_t>(source),position,static_cast<std::uint32_t>(kind),full};
      const auto remote=link_->mutate(m); apply(m); completed(remote);
    } catch(...) {abort();throw;}
  }
  Local& local_;
  std::function<Snapshot(std::size_t)> snapshot_;
  std::function<void()> abort_;
  std::uint32_t rank_;
  PipelineLink* link_;
  std::uint64_t sequence_{};
  bool failed_{};
};
} // namespace mirage::experiments::deepseek_v41::serve
