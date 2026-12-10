/**
 * @file STDPTestHelpers.h
 *
 * @brief Shared fixtures and helpers for the STDP unit tests (issue #717).
 *
 * @ingroup Testing/UnitTesting
 *
 * These helpers build STDP synapse objects without the Simulator's full setup
 * and drive them one time step at a time. They live in a header so that the
 * DynamicSTDP tests (#990) can reuse them: TestableSTDP<AllDynamicSTDPSynapses>
 * and makeSynapses<AllDynamicSTDPSynapses>() work the same way, and
 * STDPPairHarness accepts any AllSTDPSynapses.
 *
 * Construction hazards these helpers work around (see the audit comment on #717):
 *
 * - The AllSTDPSynapses(int, int) constructor leaves the STDP scalar parameters
 *   (Apos_E_, Wex_E_, ...) uninitialized. The helpers use the default
 *   constructor, which zeroes them, then call setupEdges(numVertices, maxEdges)
 *   and set every scalar explicitly.
 * - The AllEdges and AllVertices constructors register callbacks bound to
 *   `this` with the OperationManager singleton. Nothing unregisters them, so
 *   destroying the object leaves a dangling callback that a later test calling
 *   executeOperation() would invoke (OperationManagerTests does). To be safe
 *   regardless of test order, the helpers allocate these objects on the heap
 *   and deliberately never delete them.
 *   TODO: remove the deliberate leaks once crobin5Dev's move of this
 *   registration into registerOperations() reaches SharedDevelopment.
 *
 * The edge-advance code is CPU-only (it is compiled only when USE_GPU is not
 * defined), so the parts of this file that use it are too.
 */

#pragma once

#include "AllLIFNeurons.h"
#include "AllSTDPSynapses.h"
#include "EventBuffer.h"
#include "Global.h"
#include "ParameterManager.h"
#include "Simulator.h"
#include "gtest/gtest.h"
#include <set>
#include <string>

namespace stdp_test {

   /// Configuration file loaded into the Simulator singleton for the STDP
   /// tests, for its epoch length and maximum firing rate. It has no deltaT
   /// element, so Simulator::loadParameters() uses DEFAULT_dt (1e-4 s). It is
   /// the one STDP config with realistic parameter values and a graph that has
   /// edges. Paths are relative to the build directory, where the tests run.
   inline const std::string STDP_CONFIG_FILE = "../configfiles/test-tiny-xml-stdp.xml";

   /// STDP scalar parameters, one value per parameter. Defaults are the
   /// values in configfiles/test-tiny-xml-stdp.xml (units: seconds for times).
   struct STDPParams {
      BGFLOAT STDPgap = 2e-3;
      BGFLOAT tauspost = 88e-3;
      BGFLOAT tauspre = 28e-3;
      BGFLOAT taupos = 14.8e-3;
      BGFLOAT tauneg = 33.8e-3;
      BGFLOAT Wex = 5.0265e-7;
      BGFLOAT Aneg = -0.52;
      BGFLOAT Apos = 1.03;
   };

   /// An STDP synapse class (AllSTDPSynapses or a subclass) with test access
   /// to protected members. Adds no behavior.
   template <class Base = AllSTDPSynapses> class TestableSTDP : public Base {
   public:
      // Both setupEdges() overloads become public; the (int, int) one is
      // protected in the synapse classes.
      using Base::setupEdges;
#if !defined(USE_GPU)
      using Base::isSpikeQueue;
      using Base::isSpikeQueuePost;
      using Base::synapticWeightModification;
#endif

      /// Set the parameters used for excitatory synapses (the *_E_ members).
      void setExcitatoryParams(const STDPParams &p)
      {
         this->defaultSTDPgap_ = p.STDPgap;
         this->tauspost_E_ = p.tauspost;
         this->tauspre_E_ = p.tauspre;
         this->taupos_E_ = p.taupos;
         this->tauneg_E_ = p.tauneg;
         this->Wex_E_ = p.Wex;
         this->Aneg_E_ = p.Aneg;
         this->Apos_E_ = p.Apos;
      }

      /// Set the parameters used for inhibitory synapses (the *_I_ members).
      /// STDPgap has no separate inhibitory value, so p.STDPgap is ignored.
      void setInhibitoryParams(const STDPParams &p)
      {
         this->tauspost_I_ = p.tauspost;
         this->tauspre_I_ = p.tauspre;
         this->taupos_I_ = p.taupos;
         this->tauneg_I_ = p.tauneg;
         this->Wex_I_ = p.Wex;
         this->Aneg_I_ = p.Aneg;
         this->Apos_I_ = p.Apos;
      }
   };

   using TestableSTDPSynapses = TestableSTDP<AllSTDPSynapses>;

   /// Load a configuration file into the ParameterManager and the Simulator
   /// singleton, so that Simulator::getDeltaT() and friends return its values.
   /// The Simulator is a process-wide singleton shared with other test files,
   /// so call this in every fixture's SetUp() rather than relying on test order.
   inline void loadSimulatorConfig(const std::string &configFile = STDP_CONFIG_FILE)
   {
      ASSERT_TRUE(ParameterManager::getInstance().loadParameterFile(configFile))
         << "Could not load " << configFile;
      Simulator::getInstance().loadParameters();
   }

   /// Create synapses of class Base for numVertices vertices with room for
   /// maxEdges incoming edges each, with both E and I parameters set to
   /// `params`. Deliberately never deleted (see the file comment).
   template <class Base = AllSTDPSynapses>
   TestableSTDP<Base> &makeSynapses(int numVertices, int maxEdges,
                                    const STDPParams &params = STDPParams())
   {
      auto *synapses = new TestableSTDP<Base>();
      synapses->setupEdges(numVertices, maxEdges);
      synapses->setExcitatoryParams(params);
      synapses->setInhibitoryParams(params);
      return *synapses;
   }

   /// Create LIF neurons whose only initialized state is a spike-history
   /// buffer of `bufferSize` events per neuron. That is all
   /// AllSTDPSynapses::advanceEdge() reads from the neurons.
   /// Deliberately never deleted (see the file comment).
   ///
   /// Two EventBuffer asserts limit small buffers (they abort the whole test
   /// program, not just one test):
   /// - getPastEvent(offset) asserts offset > -(bufferSize - 1). advanceEdge()
   ///   walks back through the other neuron's history until it finds no spike
   ///   or leaves the 3-tau window, so keep at most bufferSize - 3 spikes per
   ///   neuron within that window.
   /// - insertEvent() asserts that one epoch holds at most bufferSize events.
   inline AllLIFNeurons &makeNeurons(int numNeurons, int bufferSize)
   {
      auto *neurons = new AllLIFNeurons();
      neurons->vertexEvents_.assign(numNeurons, EventBuffer<uint64_t>(bufferSize));
      return *neurons;
   }

#if !defined(USE_GPU)
   /// Drives one STDP synapse between a presynaptic and a postsynaptic neuron,
   /// one time step at a time, in the same order as CPUModel::advance():
   /// at each step, neurons that fire record the spike in their history and
   /// notify the edge (preSpikeHit for the outgoing edge, postSpikeHit for the
   /// incoming edge), then the edge advances.
   ///
   /// Differences from a real run:
   /// - Steps start at 0 and run consecutively. The edge's delay queues advance
   ///   once per advanceEdge() call, so steps must never be skipped.
   /// - The neurons' spike buffers never start a new epoch unless the test
   ///   calls startNewEpoch() (in a real run the recorders do, every epoch).
   /// - g_simulationStep is left at the last step run; fixtures should restore
   ///   it in TearDown().
   ///
   /// Usage:
   ///    STDPPairHarness h(synapses, neurons, edgeType::EE);
   ///    h.schedulePre(1000);
   ///    h.schedulePost(1046);
   ///    h.runThrough(1100);
   ///    EXPECT_NEAR(..., h.weight(), ...);
   class STDPPairHarness {
   public:
      static constexpr int PRE = 0;
      static constexpr int POST = 1;

      /// Adds one edge of `type` from neuron PRE to neuron POST.
      /// `synapses` must have room for at least 2 vertices; `neurons` must have
      /// at least 2 spike-history buffers.
      STDPPairHarness(AllSTDPSynapses &synapses, AllSpikingNeurons &neurons, edgeType type) :
         synapses_(synapses), neurons_(neurons)
      {
         iEdg_ = synapses_.addEdge(type, PRE, POST, Simulator::getInstance().getDeltaT());
      }

      /// The presynaptic neuron fires at `step`, which must not have been run yet.
      void schedulePre(uint64_t step)
      {
         if (step < nextStep_) {
            ADD_FAILURE() << "schedulePre(" << step << "): step already simulated";
         }
         preSteps_.insert(step);
      }

      /// The postsynaptic neuron fires at `step`, which must not have been run yet.
      void schedulePost(uint64_t step)
      {
         if (step < nextStep_) {
            ADD_FAILURE() << "schedulePost(" << step << "): step already simulated";
         }
         postSteps_.insert(step);
      }

      /// Advance from the next unsimulated step through `lastStep`, inclusive.
      void runThrough(uint64_t lastStep)
      {
         for (; nextStep_ <= lastStep; ++nextStep_) {
            g_simulationStep = nextStep_;
            if (preSteps_.count(nextStep_)) {
               neurons_.vertexEvents_[PRE].insertEvent(nextStep_);
               synapses_.preSpikeHit(iEdg_);
            }
            if (postSteps_.count(nextStep_)) {
               neurons_.vertexEvents_[POST].insertEvent(nextStep_);
               if (synapses_.allowBackPropagation()) {
                  synapses_.postSpikeHit(iEdg_);
               }
            }
            synapses_.advanceEdge(iEdg_, neurons_);
         }
      }

      /// Start a new epoch in both neurons' spike buffers, as the recorders
      /// do at the end of every epoch in a real run.
      void startNewEpoch()
      {
         neurons_.vertexEvents_[PRE].startNewEpoch();
         neurons_.vertexEvents_[POST].startNewEpoch();
      }

      BGSIZE edgeIndex() const
      {
         return iEdg_;
      }

      BGFLOAT weight() const
      {
         return synapses_.W_[iEdg_];
      }

      void setWeight(BGFLOAT w)
      {
         synapses_.W_[iEdg_] = w;
      }

      /// Axonal (presynaptic) delay of the edge, in time steps.
      int totalDelay() const
      {
         return synapses_.totalDelay_[iEdg_];
      }

   private:
      AllSTDPSynapses &synapses_;
      AllSpikingNeurons &neurons_;
      BGSIZE iEdg_ = 0;
      uint64_t nextStep_ = 0;
      std::set<uint64_t> preSteps_;
      std::set<uint64_t> postSteps_;
   };
#endif   // !defined(USE_GPU)

}   // namespace stdp_test
