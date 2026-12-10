/**
 * @file AllSTDPSynapsesTests.cpp
 *
 * @brief Unit tests for AllSTDPSynapses (CPU implementation), issue #717.
 *
 * @ingroup Testing/UnitTesting
 *
 * These are characterization tests: they pin down what the CPU STDP code does
 * now, so that later fixes change behavior only on purpose. A test whose
 * expected value may change once a modeling decision is made (decisions 1-5 in
 * the audit comment on #717) says so; it still pins today's behavior. Tests of
 * intended behavior that doesn't exist yet wait on the decision. When a test is
 * implemented and fails against today's code, give it the DISABLED_ prefix
 * until the code is fixed, so the suite stays green. No simulator code is
 * changed by these tests.
 *
 * Test suites, by area:
 *    AllSTDPSynapsesSetup                setupEdges(), createEdge(): per-edge arrays and values
 *    AllSTDPSynapsesParameters           loadParameters() from a configuration file
 *    AllSTDPSynapsesWeightModification   synapticWeightModification(): the learning window
 *    AllSTDPSynapsesLearning             weight updates for single spike pairs (via advanceEdge())
 *    AllSTDPSynapsesPairing              which spike pairs are used, and their timing
 *    AllSTDPSynapsesInhibitory           STDP on inhibitory synapses (decision 1)
 *
 * Behavior inherited from AllSpikingSynapses (tau, delay, decay) is tested in
 * AllSpikingSynapsesTests.cpp.
 *
 * stdpLearning() is private, so weight updates are tested by driving
 * advanceEdge() with STDPPairHarness (see STDPTestHelpers.h). That code is
 * CPU-only, so every suite after AllSTDPSynapsesParameters is compiled only
 * when USE_GPU is not defined.
 *
 * Time conventions: deltaT is Simulator::getDeltaT() (1e-4 s for
 * STDP_CONFIG_FILE, i.e. 10 steps per ms). Delta is
 * t_post - (t_pre + presynaptic delay); positive means pre before post.
 * With the default parameters, createEdge() gives EE edges a presynaptic delay
 * of 16 steps and other edge types 9 steps.
 *
 * Running one suite: RunTests.cpp doesn't pass the command line to
 * GoogleTest, so use the environment variable, e.g.
 *    GTEST_FILTER='AllSTDPSynapsesLearning.*' ./tests
 */

#include "STDPTestHelpers.h"
#include "gtest/gtest.h"
#include <cmath>

using namespace stdp_test;

namespace {

   /// Relative tolerance for comparisons of BGFLOAT (float) values computed
   /// by the simulator against values computed here in double.
   constexpr double REL_TOL = 1e-5;

   /// Base fixture: loads the Simulator configuration and creates synapses
   /// with the default (realistic) STDP parameters in `params`. Change
   /// `params` before calling synapses() to use other values.
   class STDPSynapsesFixture : public testing::Test {
   protected:
      void SetUp() override
      {
         savedSimulationStep_ = g_simulationStep;
         loadSimulatorConfig();
         deltaT = Simulator::getInstance().getDeltaT();
      }

      void TearDown() override
      {
         g_simulationStep = savedSimulationStep_;
      }

      /// Synapses with room for `maxEdges` incoming edges per vertex.
      TestableSTDPSynapses &synapses(int numVertices = 2, int maxEdges = 2)
      {
         return makeSynapses(numVertices, maxEdges, params);
      }

      STDPParams params;
      BGFLOAT deltaT = 0;

   private:
      uint64_t savedSimulationStep_ = 0;
   };

   /// One fixture class per test suite, so the suites can be selected by name.
   class AllSTDPSynapsesSetup : public STDPSynapsesFixture {};
   class AllSTDPSynapsesParameters : public STDPSynapsesFixture {};

   // ------------------------------------------------------------------------
   // AllSTDPSynapsesSetup
   // ------------------------------------------------------------------------

   // Smoke test for makeSynapses(): every STDP per-edge array is sized
   // numVertices * maxEdges.
   TEST_F(AllSTDPSynapsesSetup, SetupEdgesSizesPerEdgeArrays)
   {
      TestableSTDPSynapses &s = synapses(3, 4);
      const size_t expected = 3 * 4;
      EXPECT_EQ(expected, s.W_.size());
      EXPECT_EQ(expected, s.Apos_.size());
      EXPECT_EQ(expected, s.Aneg_.size());
      EXPECT_EQ(expected, s.Wex_.size());
      EXPECT_EQ(expected, s.taupos_.size());
      EXPECT_EQ(expected, s.tauneg_.size());
      EXPECT_EQ(expected, s.tauspre_.size());
      EXPECT_EQ(expected, s.tauspost_.size());
      EXPECT_EQ(expected, s.STDPgap_.size());
      EXPECT_EQ(expected, s.mupos_.size());
      EXPECT_EQ(expected, s.muneg_.size());
      EXPECT_EQ(expected, s.totalDelayPost_.size());
      EXPECT_EQ(expected, s.delayQueuePost_.size());
      EXPECT_EQ(expected, s.delayIndexPost_.size());
      EXPECT_EQ(expected, s.delayQueuePostLength_.size());
   }

   // Characterization (audit problem 4): createEdge() gives every edge type the
   // excitatory (*_E_) parameters; the *_I_ values are never used. The I values
   // are set to differ from the E values so the test can tell them apart.
   // Expected values may change with decision 1; see
   // CreateEdgeUsesInhibitoryParametersForInhibitoryEdges.
   TEST_F(AllSTDPSynapsesSetup, CreateEdgeUsesExcitatoryParametersForAllTypes)
   {
      TestableSTDPSynapses &s = synapses(2, 4);
      STDPParams inhibitory;
      inhibitory.tauspost = params.tauspost * 2;
      inhibitory.tauspre = params.tauspre * 2;
      inhibitory.taupos = params.taupos * 2;
      inhibitory.tauneg = params.tauneg * 2;
      inhibitory.Wex = params.Wex * 2;
      inhibitory.Aneg = params.Aneg * 0.5;
      inhibitory.Apos = params.Apos * 0.5;
      s.setInhibitoryParams(inhibitory);

      for (edgeType type : {edgeType::EE, edgeType::EI, edgeType::IE, edgeType::II}) {
         SCOPED_TRACE(type);
         BGSIZE iEdg = s.addEdge(type, 0, 1, deltaT);
         EXPECT_FLOAT_EQ(params.Apos, s.Apos_[iEdg]);
         EXPECT_FLOAT_EQ(params.Aneg, s.Aneg_[iEdg]);
         EXPECT_FLOAT_EQ(params.STDPgap, s.STDPgap_[iEdg]);
         EXPECT_FLOAT_EQ(params.tauspost, s.tauspost_[iEdg]);
         EXPECT_FLOAT_EQ(params.tauspre, s.tauspre_[iEdg]);
         EXPECT_FLOAT_EQ(params.taupos, s.taupos_[iEdg]);
         EXPECT_FLOAT_EQ(params.tauneg, s.tauneg_[iEdg]);
         EXPECT_FLOAT_EQ(params.Wex, s.Wex_[iEdg]);
         EXPECT_FLOAT_EQ(0, s.mupos_[iEdg]);
         EXPECT_FLOAT_EQ(0, s.muneg_[iEdg]);
      }
   }

   TEST_F(AllSTDPSynapsesSetup, CreateEdgeUsesInhibitoryParametersForInhibitoryEdges)
   {
      // Intended behavior, if decision 1 gives inhibitory synapses their own
      // parameters: edges get the *_I_ values according to the rule chosen.
      // Also decide whether "i"/"e" refers to the presynaptic or the
      // postsynaptic neuron. Fails today (see the test above).
      GTEST_SKIP() << "TODO(#717): depends on decision 1 (inhibitory plasticity)";
   }

   TEST_F(AllSTDPSynapsesSetup, CreateEdgeSetsZeroPostsynapticDelay)
   {
      // totalDelayPost_ == 0 for every edge type (AllSTDPSynapses.cpp:218):
      // the backpropagating spike reaches the synapse in the same step.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesSetup, CreateEdgeSetsInitialWeightAndSign)
   {
      // createEdge() sets W = edgSign(type) * 10e-9 for every type (II and IE
      // negative, EI and EE positive). ConnStatic later overwrites W from the
      // GraphML file.
      GTEST_SKIP() << "TODO(#717)";
   }

   // ------------------------------------------------------------------------
   // AllSTDPSynapsesParameters
   // ------------------------------------------------------------------------

   TEST_F(AllSTDPSynapsesParameters, LoadParametersReadsAllValues)
   {
      // Default-construct an AllSTDPSynapses, call loadParameters() with
      // STDP_CONFIG_FILE loaded, and check every *_E_ and *_I_ scalar and
      // defaultSTDPgap_ against the file.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesParameters, MissingParameterIsAnError)
   {
      // Today the return value of getBGFloatByXpath is ignored
      // (AllSTDPSynapses.cpp:98-112), so a missing parameter stays at 0; a
      // missing Wex then clips every synapse to 0 at its first learning event.
      // Intended behavior (error, warning, default) still to be decided.
      GTEST_SKIP() << "TODO(#717)";
   }

#if !defined(USE_GPU)

   /// Fixture for tests that drive a synapse with STDPPairHarness.
   class STDPPairFixture : public STDPSynapsesFixture {
   protected:
      /// Make a harness with one edge of `type` from neuron 0 to neuron 1.
      /// `bufferSize` is the spike-history capacity per neuron; see the
      /// limits in makeNeurons().
      STDPPairHarness harness(edgeType type = edgeType::EE, int bufferSize = 1000)
      {
         return STDPPairHarness(synapses(), makeNeurons(2, bufferSize), type);
      }

      /// Number of time steps in `seconds`.
      uint64_t steps(double seconds) const
      {
         return static_cast<uint64_t>(std::lround(seconds / deltaT));
      }
   };

   class AllSTDPSynapsesWeightModification : public STDPSynapsesFixture {};
   class AllSTDPSynapsesLearning : public STDPPairFixture {};
   class AllSTDPSynapsesPairing : public STDPPairFixture {};
   class AllSTDPSynapsesInhibitory : public STDPPairFixture {};

   // ------------------------------------------------------------------------
   // AllSTDPSynapsesWeightModification
   // Pure function of delta (mupos = muneg = 0); no harness needed.
   // ------------------------------------------------------------------------

   // Smoke test for synapticWeightModification() access, and a
   // characterization of the potentiation branch at one point.
   TEST_F(AllSTDPSynapsesWeightModification, PotentiationAtFiveMilliseconds)
   {
      TestableSTDPSynapses &s = synapses();
      BGSIZE iEdg = s.addEdge(edgeType::EE, 0, 1, deltaT);
      const double delta = 5e-3;
      const double expected = params.Apos * std::exp(-delta / params.taupos);
      BGFLOAT dw = s.synapticWeightModification(iEdg, s.W_[iEdg], delta);
      EXPECT_NEAR(expected, dw, std::fabs(expected) * REL_TOL);
   }

   TEST_F(AllSTDPSynapsesWeightModification, PotentiationFollowsExponentialWindow)
   {
      // dw(delta) == Apos * exp(-delta / taupos) at several delta > STDPgap,
      // e.g. 2.1, 5, 10, 30 ms. Expected values may change with decision 2.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesWeightModification, DepressionFollowsExponentialWindow)
   {
      // dw(delta) == Aneg * exp(delta / tauneg) at several delta < -STDPgap.
      // (The header documents exp(-Delta/tauneg), which is wrong.) Expected
      // values may change with decision 2.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesWeightModification, NoChangeInsideSTDPgap)
   {
      // Characterization: dw == 0 for |delta| < STDPgap, e.g. 0, +-1,
      // +-1.9 ms. Avoid exactly +-2 ms: float rounding. Decision 5 may remove
      // the gap; then update or disable this test.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesWeightModification, ChangeJustOutsideSTDPgap)
   {
      // Characterization: dw != 0 at delta = +-2.1 ms.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesWeightModification, IgnoresWeightArgument)
   {
      // Characterization: synapticWeightModification() reads W_[iEdg], not its
      // synapticWeight argument (AllSTDPSynapses.cpp:378). Visible only with
      // mupos or muneg != 0.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesWeightModification, SoftBoundExponents)
   {
      // With mupos, muneg != 0: dw scales by ((Wex - |W|) / Wex)^mupos for
      // potentiation and (|W| / Wex)^muneg for depression (Guetig et al. 2003).
      // createEdge() always sets them to 0, so set them directly.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesWeightModification, LearningIgnoresTauspreAndTauspost)
   {
      // Characterization: epre = epost = 1 (AllSTDPSynapses.cpp:282-283), so
      // the Froemke & Dan suppression terms are not used, and changing
      // tauspre_ or tauspost_ has no effect on any weight change. Decision 2
      // may change this.
      GTEST_SKIP() << "TODO(#717)";
   }

   // ------------------------------------------------------------------------
   // AllSTDPSynapsesLearning
   // Weight updates for single spike pairs, through advanceEdge().
   // ------------------------------------------------------------------------

   // Smoke test for STDPPairHarness, and a characterization of one
   // pre-before-post pair: W is multiplied by (1 + Apos * exp(-delta / taupos))
   // exactly once, with delta measured from the presynaptic arrival.
   TEST_F(AllSTDPSynapsesLearning, SinglePrePostPairPotentiatesOnce)
   {
      STDPPairHarness h = harness();
      const BGFLOAT w0 = h.weight();
      ASSERT_GT(w0, 0);

      const uint64_t preStep = 1000;
      const uint64_t arrival = preStep + h.totalDelay();
      const uint64_t postStep = arrival + steps(3e-3);   // delta = +3 ms
      h.schedulePre(preStep);
      h.schedulePost(postStep);

      h.runThrough(postStep - 1);
      EXPECT_FLOAT_EQ(w0, h.weight()) << "weight changed before the post spike";

      h.runThrough(postStep);
      const double delta = (postStep - arrival) * deltaT;
      const double expected = w0 * (1.0 + params.Apos * std::exp(-delta / params.taupos));
      EXPECT_NEAR(expected, h.weight(), expected * REL_TOL);

      const BGFLOAT afterPair = h.weight();
      h.runThrough(postStep + steps(200e-3));
      EXPECT_FLOAT_EQ(afterPair, h.weight()) << "the pair was used more than once";
   }

   TEST_F(AllSTDPSynapsesLearning, SinglePostPrePairDepressesOnce)
   {
      // Mirror image: post fires, then the pre spike arrives 3 ms later.
      // W *= 1 + Aneg * exp(-3 ms / tauneg), once.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesLearning, CoincidentPairInsideGapNoChange)
   {
      // Characterization: pre arrival and post spike within STDPgap of each
      // other leave W unchanged (the #829 fix, fabs(delta) <= STDPgap).
      // Decision 5 may remove the gap; then update or disable this test.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesLearning, ClipAtWexKeepsSign)
   {
      // Start W just below Wex and potentiate: W == edgSign(type) * Wex.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesLearning, ClipForcesSignFromEdgeType)
   {
      // Characterization (audit problem 5): an EE edge with W set to
      // -0.9 * Wex (setWeight()), potentiated past |W| = Wex, ends with
      // W == +Wex, because the clip uses edgSign(type), not the sign of W
      // (AllSTDPSynapses.cpp:429-431). Whether a wrong-sign weight should be
      // an error is a separate question.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesLearning, NegativeScalingRatioClampsWeightToZero)
   {
      // Intended behavior if decision 4 adds a floor: with |Aneg| > 1 (or a
      // test subclass overriding synapticWeightModification), a scaling ratio
      // < 0 gives W == 0. Today the CPU flips W's sign, and leaves W unchanged
      // at ratio == 0 (AllSTDPSynapses.cpp:420-427).
      GTEST_SKIP() << "TODO(#717): depends on decision 4 (ratio floor)";
   }

   TEST_F(AllSTDPSynapsesLearning, PairsComposeMultiplicatively)
   {
      // Characterization: one post spike paired with two earlier pre arrivals
      // gives W * (1 + F1) * (1 + F2), not W * (1 + F1 + F2) (Froemke & Dan's
      // independent model). Decision 2 may change this.
      GTEST_SKIP() << "TODO(#717)";
   }

   // ------------------------------------------------------------------------
   // AllSTDPSynapsesPairing
   // Which spike pairs are used, and how delta is measured.
   // ------------------------------------------------------------------------

   TEST_F(AllSTDPSynapsesPairing, EachPairCountedOnce)
   {
      // Several pre and post spikes interleaved; count the weight changes and
      // check each pre/post pair contributes exactly once (#53).
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesPairing, DeltaMeasuredFromPresynapticArrival)
   {
      // Pre fires at step 1000; with totalDelay = d, post at 1000 + d + 30
      // gives delta = +3 ms (not 3 ms + d). Backpropagation delay is 0.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesPairing, PreSpikeNotYetArrivedIsNotPaired)
   {
      // A post spike between a pre spike and its arrival is not paired with
      // it at the post spike (t_pre + delay > now); the pair is used when the
      // pre spike arrives, as post-before-pre. With the default parameters
      // that pair has |delta| < delay (1.6 ms for EE), inside STDPgap (2 ms),
      // so W wouldn't change either way. Set params.STDPgap below the delay
      // (e.g. 0.5e-3) before harness(), then check that W is unchanged at the
      // post step and depressed at the arrival step.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesPairing, PairingWindowCutsOffAtThreeTau)
   {
      // Pairs with delta >= 3 * taupos (or <= -3 * tauneg) cause no change;
      // the pairing loops stop there (AllSTDPSynapses.cpp:310, :345).
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesPairing, NoPairingAcrossEpochBoundary)
   {
      // Characterization: pre spike, then h.startNewEpoch() (as the recorders
      // do every epoch), then a post spike 3 ms after the pre arrival: W is
      // unchanged, because getPastEvent() no longer sees the earlier epoch.
      // Decision 3 may change this.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_F(AllSTDPSynapsesPairing, PairingContinuesAfterBufferWrap)
   {
      // #993: pairing should continue after a neuron's spike buffer wraps.
      // Recipe (see makeNeurons() for the two EventBuffer asserts this must
      // avoid): harness(edgeType::EE, 8); fire each neuron a few times, spaced
      // more than 3 * tauneg (about 101 ms) apart; h.startNewEpoch(); then fire
      // until the buffer's end index wraps past the end of the vector, and
      // check that a pre/post pair after the wrap changes W. Fails today:
      // give it the DISABLED_ prefix until #993 is fixed.
      GTEST_SKIP() << "TODO(#717, #993)";
   }

   // ------------------------------------------------------------------------
   // AllSTDPSynapsesInhibitory (decision 1)
   // ------------------------------------------------------------------------

   TEST_F(AllSTDPSynapsesInhibitory, InhibitorySynapsePlasticityPolicy)
   {
      // IE edge (W < 0), pre-before-post pair. Today the CPU applies the
      // excitatory rule to |W| (inhibition gets stronger); the GPU leaves
      // W < 0 unchanged. Assert the chosen policy.
      GTEST_SKIP() << "TODO(#717): depends on decision 1 (inhibitory plasticity)";
   }

   TEST_F(AllSTDPSynapsesInhibitory, InhibitoryWeightNeverChangesSign)
   {
      // Under any policy, repeated potentiation and depression never makes an
      // inhibitory weight positive.
      GTEST_SKIP() << "TODO(#717): depends on decisions 1 and 4";
   }

#endif   // !defined(USE_GPU)

}   // namespace
