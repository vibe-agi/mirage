// Deterministic qualification order over the real serving replica and cursors.
// This is a gate, not an HTTP scheduler. Every digest below is committed history.
#pragma once
#include "prefill_driver.hpp"
#include "../../../modules/tp2_serving/session_replica.hpp"
#include <ostream>

namespace mirage::experiments::deepseek_v41::serve {
template<class States>
void run_resident_gate(tp2_serving::SessionReplica<States>& replica, std::uint64_t vocab,
                       tp2_serving::MemoryGuard* guard, std::ostream& out,
                       tp2_serving::SpeculationConfig speculation = {}) {
  // D2: with the serve's speculation config the gate's generations verify (DSpark,
  // joint verify when interleaved) exactly as serving does; default: plain steps.
  namespace service = model_service;
  using Model = tp2_serving::ReplicaSlotModel<States>;
  const auto count = replica.states().slot_count();
  const auto require = [](bool ok,const char* why) { if(!ok) throw std::runtime_error(why); };
  require(count>=2 && count<=8,"resident gate needs two through eight states");
  std::vector<std::unique_ptr<Model>> models;
  std::vector<service::SlotModel*> slots;
  for(std::size_t slot=0;slot<count;++slot) {
    models.push_back(std::make_unique<Model>(replica,slot,guard,speculation)); slots.push_back(models.back().get());
  }
  struct Evidence {
    std::vector<std::int64_t> tokens,history;
    std::uint64_t digest{},position{},reused{};
  };
  const auto reset = [&] { for(std::size_t slot=0;slot<count;++slot) replica.reset(slot); };
  const auto finish = [&](service::SessionEngine& engine,std::size_t slot,Evidence& e,
                          const service::GenerateResult& result) {
    // D2: with speculation the last verify's rows stay provisional until the next
    // command resolves them (serving does that on the next request): commit the
    // served rows before reading the native position. A no-op without a verify.
    replica.resolve();
    const auto history=engine.history(slot);
    e.history.assign(history.begin(),history.end()); e.digest=engine.digest(slot);
    e.position=replica.hooks().state_snapshot(slot).position; e.reused=result.reused;
    require(result.stop==service::SessionStopReason::cancelled || e.tokens.size()==16,
            "resident gate generation ended before sixteen outputs");
    require(e.position==history.size() && e.position==result.position && e.digest==result.digest,
            "resident gate actual history/position differs");
  };
  const auto equal = [&](const Evidence& actual,const Evidence& reference) {
    require(actual.tokens==reference.tokens && actual.history==reference.history &&
            actual.digest==reference.digest && actual.position==reference.position,
            "resident gate isolated/interleaved evidence differs");
  };
  const std::atomic_bool cancel{false};
  std::uint64_t order=0;
  const auto advance = [&](service::SessionEngine& engine,service::RequestCursorId cursor,
                           std::size_t slot,Evidence& evidence,const char* phase) {
    const auto before=replica.hooks().state_snapshot(slot).position;
    service::GenerateObserver observer;
    observer.token=[&](std::int64_t token){evidence.tokens.push_back(token);return true;};
    const auto result=engine.advance(cursor,service::AdvanceBudget{256},observer,cancel);
    const auto after=replica.hooks().state_snapshot(slot);
    out << "v41_resident_gate_progress order=" << ++order << " phase=" << phase << " slot=" << slot
        << " before=" << before << " position=" << after.position << " generation=" << after.generation
        << " capacity=" << after.max_positions << " terminal=" << bool(result) << '\n';
    if(result) finish(engine,slot,evidence,*result);
    return result;
  };
  const auto complete = [&](service::SessionEngine& engine,const service::GenerateCommand& command,
                            const char* phase) {
    Evidence evidence; const auto cursor=engine.begin(command);
    while(!advance(engine,cursor,command.slot,evidence,phase)) {}
    return evidence;
  };
  const auto compare_line = [&](const char* phase,std::size_t slot,const Evidence& e) {
    out << "v41_resident_gate_evidence phase=" << phase << " slot=" << slot << " position=" << e.position
        << " reused=" << e.reused << " history_digest=" << e.digest << " generated=";
    for(const auto token:e.tokens) out << token << ',';
    out << " match=1\n";
  };
  for(const bool sampled : {false,true}) {
    out << "v41_resident_gate_mode sampling=" << (sampled?"temperature1_top_p.95_seed7":"greedy")
        << " diagnostics=aggregate budget=256 outputs=16\n";
    const service::SamplingParams sampling=sampled?service::SamplingParams{1.F,.95F,0,7}:service::SamplingParams{};
    const std::array<std::size_t,8> lengths{301,302,513,769,1025,1281,1537,1793};
    std::vector<service::GenerateCommand> commands(count);
    std::vector<Evidence> reference(count),alternating(count);
    for(std::size_t slot=0;slot<count;++slot) {
      auto& c=commands[slot]; c.request_id="gate-"+std::to_string(slot); c.slot=slot;
      c.append=synthetic_tokens(671+static_cast<std::int64_t>(slot)*97,lengths[slot],vocab);
      c.keep_digest=service::history_digest_seed; c.max_new_tokens=16; c.sampling=sampling;
      c.eos_ids={static_cast<std::int64_t>(vocab-1)};
    }
    reset();
    { service::SessionEngine engine(slots,vocab);
      for(std::size_t slot=0;slot<count;++slot) reference[slot]=complete(engine,commands[slot],"isolated"); }
    reset();
    { service::SessionEngine engine(slots,vocab);
      std::vector<service::RequestCursorId> cursors;
      for(const auto& command:commands) cursors.push_back(engine.begin(command));
      std::vector<bool> done(count); std::size_t remaining=count;
      bool progress_proved=false;
      while(remaining) {
        for(std::size_t slot=0;slot<count;++slot) if(!done[slot]) {
          if(advance(engine,cursors[slot],slot,alternating[slot],"alternating")) {done[slot]=true;--remaining;}
        }
        if(!progress_proved) {
          for(std::size_t slot=0;slot<2;++slot) {
            const auto position=replica.hooks().state_snapshot(slot).position;
            require(position>0 && position<commands[slot].append.size()-1 && !done[slot],
                    "two cursors did not progress before prompt completion");
          }
          progress_proved=true;
          out << "v41_resident_gate_two_cursors_before_prefill_complete=1\n";
        }
      }
      for(std::size_t slot=0;slot<count;++slot) {equal(alternating[slot],reference[slot]);compare_line("alternating",slot,alternating[slot]);}
    }
    reset();
    { service::SessionEngine engine(slots,vocab);
      Evidence cancelled,other;
      const auto first=engine.begin(commands[0]),second=engine.begin(commands[1]);
      require(!advance(engine,first,0,cancelled,"cancel-start"),"cancel cursor completed too early");
      require(!advance(engine,second,1,other,"cancel-peer"),"peer completed too early");
      const auto before=replica.hooks().state_snapshot(0);
      engine.cancel(first);
      const auto result=advance(engine,first,0,cancelled,"cancel");
      require(result && result->stop==service::SessionStopReason::cancelled &&
              before==replica.hooks().state_snapshot(0),"cancellation changed native history");
      while(!advance(engine,second,1,other,"cancel-peer")) {}
      equal(other,reference[1]);compare_line("cancel-peer",1,other);
      require(before==replica.hooks().state_snapshot(0) && engine.digest(0)==cancelled.digest,
              "peer completion changed cancelled history");
    }
    // Both odd and even retained prefixes: compare fork and child rollback
    // against fresh execution, and reject mutation of a leased source.
    for(const std::size_t prefix : {301U,302U}) {
      auto source=commands[0]; source.append=synthetic_tokens(191,513,vocab);
      source.rollback_points={301,302};
      auto forked=commands[1]; forked.keep=prefix; forked.fork_from=0;
      forked.append=synthetic_tokens(991,9,vocab);
      std::uint64_t digest=service::history_digest_seed;
      for(std::size_t i=0;i<prefix;++i) digest=service::history_digest_push(digest,source.append[i]);
      forked.keep_digest=digest;
      auto rollback=forked; rollback.fork_from.reset(); rollback.append=synthetic_tokens(997,11,vocab);
      auto fresh = [&](const service::GenerateCommand& continuation) {
        auto command=continuation; command.keep=0; command.keep_digest=service::history_digest_seed;
        command.fork_from.reset(); command.append.assign(source.append.begin(),source.append.begin()+prefix);
        command.append.insert(command.append.end(),continuation.append.begin(),continuation.append.end());
        reset(); service::SessionEngine engine(slots,vocab); return complete(engine,command,"prefix-reference");
      };
      const auto fork_reference=fresh(forked),rollback_reference=fresh(rollback);
      auto continuation=source;
      continuation.append=synthetic_tokens(1099,9,vocab);
      continuation.rollback_points.clear();
      Evidence source_reference,continuation_reference;
      reset();
      {
        service::SessionEngine isolated(slots,vocab);
        source_reference=complete(isolated,source,"source-reference");
        continuation.keep=source_reference.position;
        continuation.keep_digest=source_reference.digest;
        continuation_reference=complete(isolated,continuation,"source-continuation-reference");
      }
      reset(); service::SessionEngine engine(slots,vocab);
      const auto source_evidence=complete(engine,source,"fork-source");
      equal(source_evidence,source_reference);
      require(replica.states().best(0,prefix)==prefix,"fork prefix checkpoint missing");
      const auto source_snapshot=replica.hooks().state_snapshot(0);
      const auto cursor=engine.begin(forked);
      bool refused=false;
      try { static_cast<void>(engine.begin(source)); } catch(const service::RequestRejected&) { refused=true; }
      require(refused,"fork source lease allowed mutation");
      Evidence fork_evidence;
      while(!advance(engine,cursor,1,fork_evidence,"fork")) {}
      equal(fork_evidence,fork_reference); compare_line("fork",1,fork_evidence);
      require(fork_evidence.reused==prefix,"fork did not reuse retained checkpoint");
      require(replica.hooks().state_snapshot(0)==source_snapshot && engine.digest(0)==source_evidence.digest &&
              std::vector<std::int64_t>(engine.history(0).begin(),engine.history(0).end())==source_evidence.history,
              "fork mutated its source");
      require(replica.states().best(1,prefix)==prefix,"fork did not retain checkpoint");
      // The source lease is released after the fork. Continue the source
      // while its child's rollback cursor runs, and compare both streams.
      const auto continuing=engine.begin(continuation),rolling=engine.begin(rollback);
      Evidence continuation_evidence,rollback_evidence;
      bool source_done=false,child_done=false;
      while(!source_done || !child_done) {
        if(!child_done) child_done=bool(advance(engine,rolling,1,rollback_evidence,"rollback"));
        if(!source_done) source_done=bool(advance(engine,continuing,0,continuation_evidence,"source-continuation"));
      }
      equal(rollback_evidence,rollback_reference);compare_line("rollback",1,rollback_evidence);
      equal(continuation_evidence,continuation_reference);compare_line("source-continuation",0,continuation_evidence);
      require(rollback_evidence.reused==prefix,"rollback did not reuse retained checkpoint");
      out << "v41_resident_gate_prefix prefix=" << prefix << " source_lease_rejected=1 source_lease_released=1 retained_checkpoint=1\n";
    }
    // KV6: fork from a busy source. The source is prepared and decoding (with
    // the serve's speculation: verifies, carried rows) when the fork begins; the
    // two then advance interleaved, and both streams equal fresh execution.
    {
      constexpr std::size_t prefix=301;
      auto source=commands[0]; source.append=synthetic_tokens(191,513,vocab); source.rollback_points={301};
      auto forked=commands[1]; forked.keep=prefix; forked.fork_from=0;
      forked.append=synthetic_tokens(991,9,vocab);
      std::uint64_t digest=service::history_digest_seed;
      for(std::size_t i=0;i<prefix;++i) digest=service::history_digest_push(digest,source.append[i]);
      forked.keep_digest=digest;
      auto fresh=forked; fresh.keep=0; fresh.keep_digest=service::history_digest_seed; fresh.fork_from.reset();
      fresh.append.assign(source.append.begin(),source.append.begin()+prefix);
      fresh.append.insert(fresh.append.end(),forked.append.begin(),forked.append.end());
      Evidence fork_reference,source_reference;
      reset(); { service::SessionEngine isolated(slots,vocab); fork_reference=complete(isolated,fresh,"live-fork-reference"); }
      reset(); { service::SessionEngine isolated(slots,vocab); source_reference=complete(isolated,source,"live-source-reference"); }
      reset(); service::SessionEngine engine(slots,vocab);
      const auto running=engine.begin(source);
      Evidence source_evidence,fork_evidence;
      bool source_done=false,fork_done=false;
      while(!source_done && source_evidence.tokens.size()<2)
        source_done=bool(advance(engine,running,0,source_evidence,"live-source"));
      require(!source_done && replica.states().best(0,prefix)==prefix,
              "live source finished before the fork or lacks its checkpoint");
      const auto cursor=engine.begin(forked);
      while(!source_done || !fork_done) {
        if(!fork_done) fork_done=bool(advance(engine,cursor,1,fork_evidence,"live-fork"));
        if(!source_done) source_done=bool(advance(engine,running,0,source_evidence,"live-source"));
      }
      equal(fork_evidence,fork_reference); compare_line("live-fork",1,fork_evidence);
      equal(source_evidence,source_reference); compare_line("live-source",0,source_evidence);
      require(fork_evidence.reused==prefix,"live fork did not reuse the source checkpoint");
      out << "v41_resident_gate_live_fork prefix=" << prefix << " beside_decoding_source=1\n";
    }
  }
  out << "v41_resident_gate_result=PASS diagnostics=aggregate\n";
}
} // namespace mirage::experiments::deepseek_v41::serve
