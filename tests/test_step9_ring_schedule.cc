// M4 preparation: backend-neutral Ring schedule. CPU_ONLY.
#include <set>
#include <tuple>

#include "gclab/common/error.h"
#include "gclab/common/ring_schedule.h"
#include "testlib.h"

using namespace gclab;

TEST(ring_schedule_has_two_phases_and_expected_peers) {
  constexpr int kRanks = 4;
  const auto schedule = make_ring_allreduce_schedule(kRanks, 1);
  CHECK_EQ(schedule.size(), std::size_t{6});
  for (int step = 0; step < kRanks - 1; ++step) {
    const RingStep& rs = schedule[static_cast<std::size_t>(step)];
    CHECK(rs.phase == RingPhase::ReduceScatter);
    CHECK_EQ(rs.step, step);
    CHECK_EQ(rs.send_peer, 2);
    CHECK_EQ(rs.recv_peer, 0);

    const RingStep& ag = schedule[static_cast<std::size_t>(kRanks - 1 + step)];
    CHECK(ag.phase == RingPhase::AllGather);
    CHECK_EQ(ag.step, step);
    CHECK_EQ(ag.send_peer, 2);
    CHECK_EQ(ag.recv_peer, 0);
  }
}

TEST(ring_schedule_matches_neighbor_blocks_between_ranks) {
  for (int nranks = 2; nranks <= 16; ++nranks) {
    for (int rank = 0; rank < nranks; ++rank) {
      const int right = (rank + 1) % nranks;
      const auto local = make_ring_allreduce_schedule(nranks, rank);
      const auto neighbor = make_ring_allreduce_schedule(nranks, right);
      CHECK_EQ(local.size(), neighbor.size());
      for (std::size_t index = 0; index < local.size(); ++index) {
        CHECK_EQ(local[index].send_peer, right);
        CHECK_EQ(neighbor[index].recv_peer, rank);
        CHECK_EQ(local[index].send_block, neighbor[index].recv_block);
      }
    }
  }
}

TEST(ring_schedule_reduces_and_gathers_every_block) {
  constexpr int kRanks = 7;
  for (int rank = 0; rank < kRanks; ++rank) {
    const auto schedule = make_ring_allreduce_schedule(kRanks, rank);
    std::set<int> reduced_blocks;
    std::set<int> gathered_blocks;
    for (const RingStep& step : schedule) {
      CHECK(step.send_block >= 0 && step.send_block < kRanks);
      CHECK(step.recv_block >= 0 && step.recv_block < kRanks);
      if (step.phase == RingPhase::ReduceScatter) {
        reduced_blocks.insert(step.recv_block);
      } else {
        gathered_blocks.insert(step.recv_block);
      }
    }
    CHECK_EQ(reduced_blocks.size(), std::size_t{kRanks - 1});
    CHECK_EQ(gathered_blocks.size(), std::size_t{kRanks - 1});
  }
}

TEST(ring_schedule_validates_world_and_rank) {
  CHECK_THROWS(make_ring_allreduce_schedule(0, 0), gclab::CommError);
  CHECK_THROWS(make_ring_allreduce_schedule(2, -1), gclab::CommError);
  CHECK_THROWS(make_ring_allreduce_schedule(2, 2), gclab::CommError);
  CHECK(make_ring_allreduce_schedule(1, 0).empty());
}
