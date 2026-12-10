/**
 * @file AllSpikingSynapsesTests.cpp
 *
 * @brief Unit tests for AllSpikingSynapses.
 *
 * @ingroup Testing/UnitTesting
 *
 * AllSTDPSynapses inherits its tau, delay and decay handling from this class,
 * so these tests cover that part of the STDP audit (issue #717, problems 7
 * and 8). They apply to every spiking synapse class, not only STDP.
 */

#include "gtest/gtest.h"

namespace {

   TEST(AllSpikingSynapsesCreateEdge, SetsDelayInSteps)
   {
      // totalDelay_ = int(delay / deltaT) + 1 (AllSpikingSynapses.cpp:198),
      // with delays hard-coded per type: EE 1.5 ms, others 0.8 ms. At
      // deltaT = 1e-4 s that is 16 steps for EE and 9 for the others (computed
      // in float; watch for rounding).
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST(AllSpikingSynapsesCreateEdge, IgnoresConfiguredTauAndDelay)
   {
      // Characterization (audit problem 8): createEdge() hard-codes tau_
      // (II/IE 6e-3, EI/EE 3e-3) and the delays (AllSpikingSynapses.cpp:178-202),
      // ignoring the //tau and //delay values that loadParameters() reads.
      // Load parameters with different values and check they have no effect.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST(AllSpikingSynapsesCreateEdge, SetsDecayFromTau)
   {
      // decay_[iEdg] == exp(-deltaT / tau_[iEdg]) after createEdge(). Audit
      // problem 7: decay is computed only inside assert(updateDecay(...))
      // (AllSpikingSynapses.cpp:84), so this would fail in a build that
      // defines NDEBUG (none does today).
      GTEST_SKIP() << "TODO(#717)";
   }

}   // namespace
