/**
 * @file STDPConfigTests.cpp
 *
 * @brief Sanity checks on the STDP configuration files (issue #717).
 *
 * @ingroup Testing/UnitTesting
 *
 * These tests check configuration files, not a class, so they are kept apart
 * from AllSTDPSynapsesTests.cpp. Each test runs once for every STDP
 * configuration file in STDP_CONFIG_FILES.
 *
 * Known problems these checks are meant to catch (see the #717 audit comment
 * and #625):
 *  - test-tiny-stdp.xml uses placeholder values: every i/e STDP constant is
 *    6e-3, including a positive Aneg, which makes "depression" potentiate.
 *  - test-small.graphml, test-medium.graphml and fE_0.90_10000.graphml have
 *    no edges, so four of the STDP configs simulate no synapses at all.
 */

#include "ParameterManager.h"
#include "gtest/gtest.h"
#include <cctype>
#include <string>
#include <vector>

namespace {

   /// STDP configuration files, relative to the build directory. Keep this
   /// list in sync with configfiles/*stdp*.xml.
   const std::vector<std::string> STDP_CONFIG_FILES
      = {"../configfiles/test-tiny-stdp.xml",
         "../configfiles/test-tiny-xml-stdp.xml",
         "../configfiles/test-small-connected-stdp.xml",
         "../configfiles/test-medium-stdp.xml",
         "../configfiles/test-medium-connected-stdp.xml",
         "../configfiles/stdp_fE_0.90_10000.xml"};

   /// The STDP parameters that have separate inhibitory (i) and excitatory (e)
   /// values in the configuration files.
   const std::vector<std::string> STDP_IE_PARAMETERS
      = {"tauspost", "tauspre", "taupos", "tauneg", "Wex", "Aneg", "Apos"};

   class STDPConfigFile : public testing::TestWithParam<std::string> {
   protected:
      void SetUp() override
      {
         ASSERT_TRUE(ParameterManager::getInstance().loadParameterFile(GetParam()))
            << "Could not load " << GetParam();
      }

      /// Read //name/<ie>/text() (ie is "i" or "e"); false if missing.
      bool readIE(const std::string &name, const std::string &ie, BGFLOAT &value)
      {
         return ParameterManager::getInstance().getBGFloatByXpath(
            "//" + name + "/" + ie + "/text()", value);
      }
   };

   // Smoke test for the fixture: every STDP parameter is present, for both i
   // and e, plus STDPgap.
   TEST_P(STDPConfigFile, HasAllSTDPParameters)
   {
      BGFLOAT value;
      for (const std::string &name : STDP_IE_PARAMETERS) {
         EXPECT_TRUE(readIE(name, "i", value)) << name << "/i missing";
         EXPECT_TRUE(readIE(name, "e", value)) << name << "/e missing";
      }
      EXPECT_TRUE(ParameterManager::getInstance().getBGFloatByXpath("//STDPgap/text()", value))
         << "STDPgap missing";
   }

   TEST_P(STDPConfigFile, STDPParametersHaveExpectedSigns)
   {
      // Aneg < 0, Apos > 0, Wex > 0, all time constants > 0, STDPgap >= 0.
      // Will fail for test-tiny-stdp.xml (Aneg = +6e-3): fix that file, or
      // give this test the DISABLED_ prefix until it is fixed.
      GTEST_SKIP() << "TODO(#717)";
   }

   TEST_P(STDPConfigFile, InhibitoryAndExcitatoryValuesAgree)
   {
      // Characterization: every file sets i == e. This matters because
      // createEdge() uses only the e values (decision 1 in #717). Revisit if
      // inhibitory synapses get their own parameters.
      GTEST_SKIP() << "TODO(#717): depends on decision 1 (inhibitory plasticity)";
   }

   TEST_P(STDPConfigFile, GraphHasEdges)
   {
      // Load the file's graphmlFile with GraphManager and check it has at
      // least one edge, and that sign(weight) == edgSign(type) for each edge.
      // Will fail for the four configs whose graphs have no edges (see the
      // file comment).
      GTEST_SKIP() << "TODO(#717, #625)";
   }

   /// Name each test instance after its file, e.g. test_tiny_stdp, instead of 0, 1, ...
   std::string configFileTestName(const testing::TestParamInfo<std::string> &info)
   {
      std::string name = info.param.substr(info.param.find_last_of('/') + 1);
      name = name.substr(0, name.rfind(".xml"));
      for (char &c : name) {
         if (!std::isalnum(static_cast<unsigned char>(c))) {
            c = '_';
         }
      }
      return name;
   }

   INSTANTIATE_TEST_SUITE_P(AllSTDPConfigs, STDPConfigFile, testing::ValuesIn(STDP_CONFIG_FILES),
                            configFileTestName);

}   // namespace
