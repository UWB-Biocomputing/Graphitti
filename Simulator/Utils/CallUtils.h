/**
 * @file CallUtils.h
 * @ingroup Simulator/Utils
 *
 * @brief Helpers for NG911 call field vectors and responder type conversion.
 */

#pragma once

#include "BGTypes.h"
#include "InputEvent.h"
#include "VertexType.h"
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

/// Converts an input file's clock tick to seconds.
/// @param clockTickSize  The clock_tick_size attribute of the input file
/// @param clockTickUnit  The clock_tick_unit attribute: "sec", "msec" or "usec"
/// @return The clock tick in seconds, or std::nullopt if the unit is not recognized
[[nodiscard]] inline std::optional<double> clockTickToSeconds(int clockTickSize,
                                                              const std::string &clockTickUnit)
{
   if (clockTickUnit == "sec") {
      return static_cast<double>(clockTickSize);
   }
   if (clockTickUnit == "msec") {
      return clockTickSize * 1.0e-3;
   }
   if (clockTickUnit == "usec") {
      return clockTickSize * 1.0e-6;
   }
   return std::nullopt;
}

/// Checks if an input file's clock tick equals the simulation step duration.
/// NG911 input times are used as simulation steps without conversion, so the two
/// must match (see issue #974). The comparison is relative, to allow for deltaT
/// being stored as a BGFLOAT.
/// @param clockTickSeconds  The clock tick, in seconds
/// @param deltaT            The simulation step duration, in seconds
/// @return True if the two are equal to within a relative tolerance of 1e-6
[[nodiscard]] inline bool clockTickMatchesDeltaT(double clockTickSeconds, double deltaT)
{
   return std::fabs(clockTickSeconds - deltaT) <= 1.0e-6 * std::fabs(deltaT);
}

/// Responder type codes matching vertexType enum values for EMS, FIRE, and LAW.
inline int responderTypeToInt(const std::string &type)
{
   if (type == "Law") {
      return static_cast<int>(vertexType::LAW);
   }
   if (type == "EMS") {
      return static_cast<int>(vertexType::EMS);
   }
   if (type == "Fire") {
      return static_cast<int>(vertexType::FIRE);
   }
   return static_cast<int>(vertexType::VTYPE_UNDEF);
}

inline std::string responderTypeToString(int responderType)
{
   if (responderType == static_cast<int>(vertexType::LAW)) {
      return "Law";
   }
   if (responderType == static_cast<int>(vertexType::EMS)) {
      return "EMS";
   }
   if (responderType == static_cast<int>(vertexType::FIRE)) {
      return "Fire";
   }
   return "";
}

inline Call makeCall(int vertexId, uint64_t time, int duration, BGFLOAT x, BGFLOAT y, int patience,
                     int onSiteTime, int responderType)
{
   Call call;
   call.vertexId = vertexId;
   call.time = time;
   call.duration = duration;
   call.x = x;
   call.y = y;
   call.patience = patience;
   call.onSiteTime = onSiteTime;
   call.type = responderTypeToString(responderType);
   return call;
}

inline Call makeCall(const Call &call, int responderTypeOverride = -1)
{
   if (responderTypeOverride >= 0) {
      return makeCall(call.vertexId, call.time, call.duration, call.x, call.y, call.patience,
                      call.onSiteTime, responderTypeOverride);
   }
   return makeCall(call.vertexId, call.time, call.duration, call.x, call.y, call.patience,
                   call.onSiteTime, responderTypeToInt(call.type));
}
