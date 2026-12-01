# NG911 Implementation

This page describes how Graphitti simulates an Emergency Services Communication System (ESCS), such as a Next Generation 911 (NG911) network. It covers the model's entities, the classes that implement them, their main member variables and methods, and the units of every time and distance quantity.

The model was designed and first implemented by Jardi A. Martinez Jordan, and is described in his MS thesis: [*Graph-based Modeling and Simulation of Emergency Services Communication Systems*](https://depts.washington.edu/biocomp/pubs/MartinezJordan-thesis24.pdf) (University of Washington Bothell, 2024). The thesis explains the reasoning behind the model and the mathematical models for the stochastic processes (call arrival, abandonment, redial, service time, on-site time). This page describes the code as it is now. Where the code and the thesis differ, the code is described and the difference is noted.

Related pages:

- [GraphManager and InputManager classes](GraphAndEventInputs.md): how the GraphML graph and the call input file are loaded.
- [Event buffering](eventBuffering.md): the `EventBuffer` class used for the per-call history variables.
- [Extracting the graph from GIS data](../Tools/GIStoGraph.md).

## Model overview

An ESCS is modeled as a directed graph. Each vertex is a finite-state machine with a first-in, first-out (FIFO) waiting queue. Each edge is a communication link that can hold one message (a call or a dispatch order) at a time. There are three kinds of vertex:

- **Caller Region (CALR):** a geographic area where calls originate. Calls come from the input file. There is no call generation inside the simulator.
- **Public Safety Answering Point (PSAP):** a call center. Its *servers* are call takers and its *trunks* are phone lines. A call taker answers a call, handles it for the call's `duration`, and then dispatches a responder.
- **Responder (EMS, FIRE, LAW):** a station with response units. Its *servers* are units. A unit is busy for the driving time to the incident plus the time on site.

```mermaid
flowchart LR
   CALR["Caller Region<br/>(CALR)"] -- "CP edge: call" --> PSAP
   PSAP -- "PR edge: dispatch order" --> RESP["Responder<br/>(EMS / FIRE / LAW)"]
```

A call travels Caller Region → PSAP → Responder. The graph also contains PSAP→CALR, PSAP→PSAP, Responder→PSAP and Responder→CALR edges, because the GraphML file has links in both directions. **None of those carry messages in the current code.** In particular, the thesis's "busy signal", "abandoned call", "transfer call" and "unit arrived on scene" messages (thesis Figures 4.3 and 4.4) are not implemented as messages. A busy signal is represented by the call staying on the CALR→PSAP edge (see [Redial](#redial)).

### Class map

| Role | Class | Files |
|---|---|---|
| Vertex behavior and state | `All911Vertices` | `Simulator/Vertices/NG911/All911Vertices.{h,cpp}`; GPU: `All911Vertices_d.cpp` |
| Edges (message slots) | `All911Edges` | `Simulator/Edges/NG911/All911Edges.{h,cpp}`; GPU: `All911Edges_d.cpp` |
| Vertex locations and types | `Layout911` | `Simulator/Layouts/NG911/Layout911.{h,cpp}` |
| Edge creation and topology changes | `Connections911` | `Simulator/Connections/NG911/Connections911.{h,cpp}` |
| A call's attributes | `struct Call` (derived from `InputEvent`) | `Simulator/Utils/InputEvent.h` |
| Waiting queues | `CallCircularBuffer` | `Simulator/Utils/CallCircularBuffer.h` |
| Calls being served, one slot per server | `CallSlotArrays` | `Simulator/Utils/CallSlotArrays.h` |
| Responder type conversion, `makeCall()` | free functions | `Simulator/Utils/CallUtils.h` |
| GraphML vertex attributes | `NG911VertexProperties` | `Simulator/Utils/GraphProperties.h` |
| Call input file | `InputManager<Call>` | `Simulator/Utils/InputManager.h` |
| Output | `XmlRecorder` (used by the configs); `Xml911Recorder` exists but its `saveSimData()` is commented out | `Simulator/Recorders/` |

## Time and units

**Read this section before changing any timing code.**

### The basic rule: integer times are simulation steps

Every integer time in the NG911 code is a count of simulation steps. That includes:

- call `time`, `duration`, `patience` and `onSiteTime`;
- the server countdowns;
- the recorded begin, answer and end times.

These are compared directly with `g_simulationStep`, and nothing multiplies or divides them by `deltaT`.

The input file (see [Inputs](#inputs-and-configuration)) states its time unit as a clock tick, for example `clock_tick_size="1" clock_tick_unit="sec"`. Input values are used as step counts without conversion. So **the input file's clock tick must equal `deltaT`**, the simulation step duration in seconds.

`All911Vertices::createAllVertices()` checks this at startup. It converts the clock tick to seconds with `clockTickToSeconds()` (in `CallUtils.h`; the units `sec`, `msec` and `usec` are accepted), and compares it with `deltaT` using `clockTickMatchesDeltaT()`. If they differ, or the unit is not recognized, the simulation stops with a fatal error. Converting input times to steps, so that the two can differ, is issue [#974].

`deltaT` defaults to `DEFAULT_dt` = 10<sup>-4</sup> s when the config omits it, so every NG911 config must set it. All current NG911 configs and input files use 1-second steps.

### The one computed time: driving time

The driving time is the only time the code *computes* (instead of reading from the input). It comes out in seconds and is then added to a step countdown. See [Driving time](#driving-time).

### Quantities and their units

| Quantity | Where | Unit in code | Notes |
|---|---|---|---|
| `deltaT` | config `SimParams/deltaT` | seconds per step | Default 10<sup>-4</sup>. |
| `epochDuration` | config | seconds | Steps per epoch = `epochDuration / deltaT`. |
| `maxFiringRate` | config | events per second (an `int`) | Sizes the per-call history buffers: `epochDuration * maxFiringRate` entries per vertex per epoch. Note that this uses `epochDuration` in seconds, not steps. |
| `Call::time` | input `time` | steps (file says seconds) | When the call is placed. At a responder, it is overwritten with the dispatch step. |
| `Call::duration` | input `duration` | steps (file says seconds) | Call-taker service time. |
| `Call::patience` | input `patience` | steps (file says seconds) | How long the caller will wait in the queue. |
| `Call::onSiteTime` | input `on_site_time` | steps (file says seconds) | Time a responder unit spends at the incident. |
| `Call::x`, `Call::y` | input `x`, `y` | degrees longitude, latitude | WGS84-style lon/lat from the source data. |
| `Layout911::xloc_`, `yloc_` | GraphML `x`, `y` | degrees longitude, latitude | |
| `Layout::dist_` | computed | degrees | Plain Euclidean distance in lon/lat space. Not miles. |
| `Layout911::getDistance()` | computed | degrees | Same as `dist_`. Used to choose the closest responder ([#975]). |
| `avgDrivingSpeed_` | config `AvgDrivingSpeed` | miles per hour | 30.0 in the test configs. |
| `dist2incident` | `advanceRESP` | miles | Approximate. See [Driving time](#driving-time). |
| `driveTime` | `advanceRESP` | seconds | Truncated to an `int` before use. |
| `serverCountdown_` | `All911Vertices` | steps | Remaining busy time of each server or unit. |
| `redialP_` | config `RedialP` | probability, 0 to 1 | 0.85 in the test configs (from NENA). |
| History times (begin, answer, end) | recorder output | steps | 0 is a sentinel for answer and end time of abandoned calls. |
| `utilizationHistory_` | recorder output | fraction, 0 to 1 | One entry per step per PSAP or responder. |
| `queueLengthHistory_` | recorder output | calls | One entry per step per PSAP or responder. |

## How a time step runs

`Simulator::advanceEpoch()` first runs the `loadEpochInputs` operation. That calls `All911Vertices::loadEpochInputsToVertices(currentStep, endStep)`, which copies every call with `currentStep <= time < endStep` from the `InputManager` into its Caller Region's queue.

Then, for each step, `CPUModel::advance()` runs these three phases in order. After them, `g_simulationStep` is incremented.

1. **`All911Vertices::advanceVertices()`**: the state transition phase. Each vertex is advanced by type:
   - Caller Regions with `advanceCALR()`;
   - PSAPs with `advancePSAP()`;
   - EMS, FIRE and LAW vertices with `advanceRESP()`.

   Vertices only *write* messages to their outgoing edges. They never touch another vertex's state.
2. **`All911Edges::advanceEdges()`**: does nothing. Edges are passive message slots.
3. **`All911Vertices::integrateVertexInputs()`**: the communication phase. Every PSAP and responder pulls messages from its incoming edges into its waiting queue, or drops them if the queue is full. Caller Regions are skipped.

At the end of each epoch, `Simulator` calls `updateConnections()` (see [Connections911](#connections911)) and `updateHistory()` (recording).

### One step of latency per hop

A call created at step *t* is placed on the CALR→PSAP edge and pulled into the PSAP queue during step *t*. But the PSAP only assigns it to a call taker during step *t + 1*. Dispatch works the same way: a call taker who finishes at step *t* puts the order on the PSAP→Responder edge, and the responder assigns a unit at step *t + 1*.

For example, in the thesis's small test (Appendix A), the call at step 37 with duration 169:

- is answered at 38;
- finishes at 38 + 169 = 207;
- is dispatched at 207 and taken by the responder at 208.

### Countdown semantics

When a server or unit is assigned work at step *a* with countdown *D*, the countdown is decremented once per step. It reaches 0 at step *a + D*, and that step's value is recorded as the end time.

A countdown that *starts* at 0 never goes from non-zero to 0, so the work is never recorded as finished. This happens for a call with `duration` 0, or a responder countdown of 0 ([#976]).

## Vertices: `All911Vertices`

`All911Vertices` holds the state of *all* vertices as parallel vectors indexed by vertex. This is the structure-of-arrays layout used throughout Graphitti so that the GPU version can mirror it.

### Vertex types

The type of each vertex is stored in two places:

- `Layout911` fills the generic `AllVertices::vertexTypeMap_`, a vector of `vertexType` enum values. The CPU code dispatches on this.
- `All911Vertices` stores `vertexType_`, a vector of `int`s with the same numeric values. It exists for the GPU kernels, which `switch` on the raw numbers.

| GraphML `type` | `vertexType` enum (`Simulator/Utils/VertexType.h`) | Value |
|---|---|---|
| `CALR` | `vertexType::CALR` | 3 |
| `PSAP` | `vertexType::PSAP` | 4 |
| `EMS` | `vertexType::EMS` | 5 |
| `FIRE` | `vertexType::FIRE` | 6 |
| `LAW` | `vertexType::LAW` | 7 |
| anything else, or a vertex erased by `Connections911` | `vertexType::VTYPE_UNDEF` | 0 |

A call's responder type is stored as an `int` that uses the same numbers. In the input file the types are spelled `"Law"`, `"EMS"` and `"Fire"`, which differs from the GraphML spellings. `responderTypeToInt()` and `responderTypeToString()` in `CallUtils.h` convert between the two.

### Main member variables

Every vector has one entry per vertex (`size_` entries). Inner vectors are per server or per call.

| Member | Type | Meaning, units |
|---|---|---|
| `vertexType_` | `vector<int>` | Type code, as in the table above. |
| `numServers_` | `RecordableVector<int>` | Call takers (PSAP) or response units (responder). From the GraphML `servers` attribute. 0 for CALR. |
| `numTrunks_` | `RecordableVector<int>` | Phone lines. Also the capacity of the vertex's waiting queue. From the GraphML `trunks` attribute. An `assert` requires `servers <= trunks`. |
| `maxNumberOfServers_` | `int` | Largest `numServers_` value. Every vertex's per-server arrays get this size, so the GPU arrays are uniform. |
| `busyServers_` | `vector<int>` | Servers busy, as set by the most recent advance. Used by the queue-full test. May undercount servers assigned during the same step ([#977]). |
| `vertexQueues_` | `vector<CallCircularBuffer>` | Each vertex's waiting queue. See [Call buffering](#call-buffering). |
| `servingCall_` | `vector<CallSlotArrays>` | The call each server or unit is working on. One slot per server, `maxNumberOfServers_` slots. |
| `answerTime_` | `vector<vector<uint64_t>>` | Step at which each server took its current call (steps). |
| `serverCountdown_` | `vector<vector<int>>` | Steps until each server is free; 0 means free. |
| `droppedCalls_` | `RecordableVector<int>` | Calls that found the queue full. Redials are not counted. |
| `receivedCalls_` | `RecordableVector<int>` | Calls that arrived at the vertex, including dropped ones. |
| `redialP_` | `BGFLOAT` | Probability that a caller who gets a busy signal redials. |
| `avgDrivingSpeed_` | `BGFLOAT` | Responder driving speed, in mph. |
| `inputManager_` | `InputManager<Call>` | Holds all input calls, one FIFO per Caller Region. |
| `vertexIdToNoiseIndex_` | `vector<int>` | For CALR vertices, an index 0 … n-1 into the GPU noise array (used for redial decisions). -1 for other vertices. |
| `numberOfVerticesNeedingDeviceNoise_` | `int` | Number of Caller Regions. Sizes the GPU noise buffer. |
| `beginTimeHistory_`, `answerTimeHistory_`, `endTimeHistory_` | `vector<EventBuffer<uint64_t>>` | One entry per finished call (PSAP) or finished response (responder), in steps. |
| `wasAbandonedHistory_` | `vector<EventBuffer<uint64_t>>` | 1 if the call was abandoned, otherwise 0. One entry per call. |
| `queueLengthHistory_` | `vector<EventBuffer<uint64_t>>` | Waiting-queue length, one entry per step. |
| `utilizationHistory_` | `vector<EventBuffer<float>>` | `busyServers_ / numServers_`, one entry per step. |

### Setup methods

- **`setupVertices()`**:
  - sizes every per-vertex vector;
  - registers the call attributes (`vertex_id`, `time`, `duration`, `x`, `y`, `patience`, `on_site_time`, `type`) with `inputManager_`.
- **`createAllVertices(Layout &)`**:
  - reads the input file;
  - checks that the input file's clock tick equals `deltaT`, and stops with a fatal error if not (see [Time and units](#time-and-units));
  - sets each vertex's type, servers and trunks from the `GraphManager`;
  - sizes the inner vectors. The history buffers get `epochDuration * maxFiringRate` entries (per-call histories) or `epochDuration / deltaT` entries (per-step histories). Every vertex queue gets a capacity of `epochDuration / deltaT`.
- **`loadParameters()`**: reads `RedialP` and `AvgDrivingSpeed`.
- **`loadEpochInputsToVertices(currentStep, endStep)`**: loads this epoch's calls into the Caller Region queues.
- **`registerHistoryVariables()`**: registers the recorded variables (see [Output](#output)).

### Caller Region: `advanceCALR()`

A Caller Region has exactly one outgoing edge, to its PSAP. The code assumes this and uses the first outgoing edge. Each step it:

1. **Handles a call left on the edge.** A call still on the edge means the PSAP dropped it during the previous step's communication phase. See [Redial](#redial).
2. **Sends the next call.** If the edge is free, it peeks at the head of its queue. If that call's `time <= g_simulationStep`, it pops the call and writes it to the edge with `isAvailable_ = false`.

At most one call leaves a Caller Region per step. A call whose time has come while the edge is busy waits. It keeps its original `time`, so its waiting time (and so its chance of being abandoned) includes the time spent waiting at the Caller Region. The thesis (section 4.4.6) handles this by requiring that no more than one call occurs at a Caller Region per step, by splitting regions or shortening the step.

Calls a Caller Region could not send during an epoch are still in its queue when the next epoch's calls are added. With enough backlog the queue overflows ([#979]).

### Redial

Two flags on the CALR→PSAP edge record the state of a dropped call:

- `isAvailable_ == false` means the call is still on the edge;
- `isRedial_` means the caller has decided to keep trying.

Each step, the Caller Region draws a uniform random number *u* in (0, 1). On the CPU this is `initRNG.randDblExc()`; on the GPU it comes from the noise buffer. If a call was left on the edge and it is not already a redial:

- if *u* ≥ `redialP_`, the caller gives up and the edge is freed;
- otherwise `isRedial_` is set, and the call stays on the edge to be offered again in the next communication phase.

A call already marked as a redial is retried every step until a PSAP accepts it ("redial immediately, until getting through"). Redials are not counted again in `droppedCalls_`. When the PSAP accepts the call, it clears both flags.

The CPU draws *u* every step for every Caller Region, even when no decision is needed. This uses up random numbers from `initRNG`.

The CPU and GPU random streams are different, so CPU and GPU runs take different redial decisions. Whenever calls are dropped, CPU and GPU results diverge. This is expected, and is commented at both redial sites.

### PSAP: `advancePSAP()`

Each step:

1. **Free servers whose countdown reaches 0.** Every non-zero countdown is decremented. When a countdown becomes 0, the call is finished:
   - **Record it:**
     - `wasAbandoned` = 0;
     - begin = the call's original `time`;
     - answer = `answerTime_`;
     - end = the current step.
   - **Dispatch it.** `getEdgeToClosestResponder()` picks the outgoing edge to the nearest responder of the call's type. The call is written to that edge with `time` set to the current step, so at the responder `time` means the dispatch step.
2. **Assign queued calls to free servers.** Repeat while a server is free and the queue is not empty:
   - Remove the call at the head of the queue.
   - If `patience < currentStep - call.time`, the call is **abandoned** and recorded with begin = `call.time`, answer = 0, end = 0, `wasAbandoned` = 1.
   - Otherwise, copy it into the first free server's slot in `servingCall_`, set `answerTime_` to the current step, and set `serverCountdown_` to `call.duration`.
3. **Update the busy count and the histories.** `busyServers_ = numServers_ - (servers free at the end of step 1)`. Append the queue length and utilization to the per-step histories.

Two consequences of this design:

- **Abandonment is only noticed when a call reaches the head of the queue and a server is free.** Until then, an impatient caller still holds a queue slot and a trunk. The thesis's PSAP flow diagram (Figure 4.8) says the same.
- **Service times come from the input file**, not from a distribution inside the simulator. The thesis's exponential service-time model (section 5.4) belongs to the script that generates the input file.

### Responder: `advanceRESP()`

This has the same structure as `advancePSAP()`, with three differences:

- Finished responses are recorded, but not forwarded anywhere.
- There is no abandonment check.
- A unit's countdown is `static_cast<int>(driveTime) + onSiteTime`.

The recorded begin time for a responder is the *dispatch* step, not the original call time.

### Driving time

`advanceRESP()` (CPU) and `advanceRESPVerticesDevice()` (GPU) compute:

```
lngDegreeLength = cos(yloc_[responder] * pi / 180) * 69.172   // miles per degree of longitude
latDegreeLength = 69.0                                        // miles per degree of latitude
deltaLng        = call.x - xloc_[responder]                   // degrees
deltaLat        = call.y - yloc_[responder]                   // degrees
dist2incident   = sqrt((deltaLng * lngDegreeLength)^2 + (deltaLat * latDegreeLength)^2)   // miles
driveTime       = dist2incident / avgDrivingSpeed_ * 3600     // seconds
countdown       = static_cast<int>(driveTime) + call.onSiteTime   // steps (see below)
```

This is an equirectangular (flat-Earth) approximation, using the cosine of the *responder's* latitude. For distances within a county the error is small. It is a straight-line distance, not a road distance. The thesis (section 5.5) notes that it is a first approximation.

**Units:** `driveTime` is in seconds and `onSiteTime` is in steps. The sum is a correct number of steps only when `deltaT` is 1 second, which the startup check currently guarantees. Converting `driveTime` to steps is part of [#974].

`static_cast<int>` truncates toward zero, so a drive of 59.9 s counts as 59. On the GPU the same formula is computed in `BGFLOAT` (normally `float`). Near a whole number of seconds, the GPU can truncate to a different integer than the CPU, so countdowns can differ by one step. The PR #973 review gives an example where the CPU gets 1231 and the GPU 1232. Computing in `double` on the GPU is [#982]. Even then, the device's `cos`, `sqrt` and `pow` can differ from the host's in the last bit, so an exact match is not guaranteed.

### Choosing a responder: `getEdgeToClosestResponder()`

Given the call's responder type and location, this searches the PSAP's outgoing edges for the responder of that type with the smallest `Layout911::getDistance()`. That distance is the plain Euclidean distance in **degrees**, with no cosine correction for longitude. At Seattle's latitude (about 47.6°) one degree of longitude is about 0.67 of a degree of latitude in ground distance, so this ranking can pick a responder that is not the nearest in miles ([#975]). It ignores whether the responder has a free unit. Calls simply queue at the chosen responder.

## Edges: `All911Edges`

An edge is a slot that holds at most one message. The source vertex writes it during the state transition phase, and the destination vertex reads it during the communication phase. Because only the destination reads, and only the source writes, a parallel version needs no locks. (An exception: `advancePSAP()` writes a dispatch order without checking that the edge is empty; see [#978].) This is the "pull" design described in thesis section 4.4.5.

### Edge types

The edge types come from `Layout911::edgType()`, and the enum is in `Simulator/Utils/Global.h`.

| Type | Value | From → to | Carries messages? |
|---|---|---|---|
| `CP` | 4 | Caller Region → PSAP | Yes: calls. |
| `PR` | 5 | PSAP → Responder | Yes: dispatch orders. |
| `PC` | 6 | PSAP → Caller Region | No |
| `PP` | 7 | PSAP → PSAP | No (call transfer is not implemented) |
| `RP` | 8 | Responder → PSAP | No |
| `RC` | 9 | Responder → Caller Region | No |

### Main member variables

Each vector has `maxEdgesPerVertex * numVertices` entries, indexed by edge.

| Member | Type | Meaning |
|---|---|---|
| `isAvailable_` | `vector<unsigned char>` | 1 = empty, 0 = holds a message. |
| `isRedial_` | `vector<unsigned char>` | 1 = the call on this CP edge is a redial. |
| `callVertexId_` | `vector<int>` | The Caller Region where the call originated. |
| `callTime_` | `vector<uint64_t>` | Steps. On CP edges, the call time; on PR edges, the dispatch step. |
| `callDuration_` | `vector<int>` | Steps |
| `callX_`, `callY_` | `vector<BGFLOAT>` | Incident location, in degrees longitude and latitude. |
| `callPatience_` | `vector<int>` | Steps |
| `callOnSiteTime_` | `vector<int>` | Steps |
| `callResponderType_` | `vector<int>` | `vertexType` value 5, 6 or 7. |

The base class `AllEdges` supplies `inUse_`, `sourceVertexIndex_`, `destVertexIndex_` and `type_`. `createEdge()` sets those and a weight `W_` of 10, which is unused.

## Call buffering

### `struct Call`

`Call` (in `InputEvent.h`) is the form a call takes in the `InputManager` and in the `get()`, `peek()` and `callAt()` return values. It holds:

- from `InputEvent`: `vertexId` and `time`;
- `duration`, `x`, `y`, `patience` and `onSiteTime`;
- `type`, a `std::string`.

Inside the simulation, calls are not stored as `Call` objects. Each field is kept in its own vector (structure of arrays), so the host and device layouts match. The `type` string becomes an `int`.

### `CallCircularBuffer`: the waiting queues

A ring buffer with one vector per call field (`vertexId()`, `time()`, `duration()`, `x()`, `y()`, `patience()`, `onSiteTime()`, `responderType()`) and two indices:

- `front_`: where the next call is written;
- `end_`: where the oldest call is read.

The underlying vectors have `capacity + 1` elements, so that "full" and "empty" can be told apart. The queue is empty when `front_ == end_` and full when `(front_ + 1) % bufferSize == end_`.

It provides ordinary queue methods (`put`, `get`, `peek`, `size`, `isEmpty`, `isFull`, `clear`, `resize`), plus raw index access (`getFrontIndex`, `setFrontIndex`, `getEndIndex`, `setEndIndex`) and access to the field vectors. It has no unit tests of its own yet ([#980]).

**Two different capacities are in use.** Every vertex queue is sized to `epochDuration / deltaT` calls (`stepsPerEpoch`), but the queues are used differently by vertex type:

- **Caller Region queues** are used through the normal `put` (in `InputManager::getEvents`), `peek` and `get` methods. Their capacity is the full `stepsPerEpoch`.
- **PSAP and responder queues** are accessed through raw indices, with all index arithmetic done modulo **`numTrunks_[v] + 1`**, not modulo the buffer size. This makes a queue behave as if its capacity were `numTrunks_[v]`, inside a larger buffer. The GPU code does the same, which is why the code does this.

This only works if the vertex never calls `size()`, `isFull()`, `put()` or `get()` on these queues, because those use the real buffer size. `isEmpty()` is still safe. It also requires `numTrunks_[v] <= stepsPerEpoch`. Size is computed inline, in three places: `integrateVertexInputs()`, and the end of `advancePSAP()` and of `advanceRESP()`:

```
size = front >= end ? front - end : numTrunks + 1 + front - end
```

### Queue-full rule (trunks)

In `integrateVertexInputs()`, a message arriving at PSAP or responder `v` is **dropped** if

```
queueSize >= numTrunks_[v] - busyServers_[v]
```

That is, the number of phone lines in use (calls waiting plus calls being served) can't exceed the number of trunks. The thesis's caption to Figure 4.2 gives the waiting room as trunks minus agents. The code subtracts the number of *busy* servers instead, so the waiting room grows when servers are idle.

When a message is dropped:

- if it is not a redial, `droppedCalls_` and `receivedCalls_` are incremented;
- the message stays on the edge, with `isAvailable_` still 0.

On a CP edge, the Caller Region then applies the [redial](#redial) logic. A PR edge has no such logic: a dispatch order that finds the responder's queue full just stays on the edge, and is offered again every step. It is counted in `droppedCalls_` again every step, and a newer order from the PSAP can overwrite it ([#978]).

When a message is accepted, it is copied into slot `front` of the destination queue. Then `front` advances modulo `numTrunks_ + 1`, `receivedCalls_` is incremented, and both edge flags are cleared.

### `CallSlotArrays`: calls being served

`CallSlotArrays` is a fixed-size, structure-of-arrays array with one slot per server. `servingCall_[v]` has `maxNumberOfServers_` slots, of which only the first `numServers_[v]` are used. It provides:

- `setAt(i, Call)` and `callAt(i)`, to move a whole call in or out;
- field getters (`timeAt`, `durationAt`, `xAt`, `yAt`, `patienceAt`, `onSiteTimeAt`, `responderTypeAt`).

## Layout911

`Layout911` reads the vertex attributes from GraphML and keeps each vertex's location and type.

- **`registerGraphProperties()`** registers the GraphML attributes into `NG911VertexProperties`. Its members are:
  - from the base struct: `type`, `x` and `y`;
  - `objectID`, `name`, `servers`, `trunks` and `segments`.

  `segments` is loaded but not used by the simulator.
- **`loadParameters()`**: the number of vertices is the number of nodes in the GraphML file.
- **`setup()`** fills `xloc_` (longitude) and `yloc_` (latitude). Both are `DeviceVector<BGFLOAT>`, so the GPU kernels can read them directly. It also computes the base class's pairwise distance matrix `dist_`, in degrees.
- **`generateVertexTypeMap()`** fills `vertexTypeMap_` and the lists `callerVertexList_`, `psapVertexList_` and `responderVertexList_`.
- **`edgType(src, dst)`** classifies an edge, as in the edge types table above.
- **`getDistance(v, x, y)`** returns the Euclidean distance in degrees between vertex `v` and the point (`x`, `y`).

## Connections911

- **`setup()`** creates one edge for each GraphML edge, in order of destination vertex. Graphitti's edge index map expects that order.
- **`loadParameters()`** reads `psapsToErase` and `respsToErase`.
- **`updateConnections()`** (CPU only) runs once, at the end of the first epoch. The test is `getCurrentStep() != 1`, and `getCurrentStep()` returns the epoch number, not the step number.
  - It erases `psapsToErase_` randomly chosen PSAPs, using `erasePSAP()`. Their Caller Regions and responders are reconnected to the nearest remaining PSAP, judged by `dist_` in degrees.
  - It erases `respsToErase_` randomly chosen responders, using `eraseRESP()`.
  - An erased vertex's type becomes `VTYPE_UNDEF`. `advanceVertices()` then skips it.
  - Erased and added edges are recorded in `edgesErased_` and `edgesAdded_`, and erased vertices in `verticesErased_`.
- In GPU builds, `updateConnections()` uses the base class version, so no vertices are erased ([#981]).
- Removal can only happen after the first epoch, and the vertices are chosen at random. Removing specified vertices after any epoch is [#984].

## Inputs and configuration

### Graph (GraphML)

The graph file is set by `ConnectionsParams/graphmlFile`. Each node needs:

- `type`: one of `CALR`, `PSAP`, `EMS`, `FIRE`, `LAW`;
- `x` and `y`: longitude and latitude in degrees;
- `servers` and `trunks`: integers, used for PSAPs and responders.

`objectID`, `name` and `segments` are optional descriptive attributes. Each Caller Region must have exactly one outgoing edge, to a PSAP.

### Calls (input XML)

The input file is set by `InputParams/inputFile`. Its format is described in [GraphAndEventInputs.md](GraphAndEventInputs.md#event-inputs). Each `<event>` has:

- `vertex_id`: the Caller Region index;
- `time`, `duration`, `patience` and `on_site_time`: whole numbers, used as **steps** (see [Time and units](#time-and-units));
- `x` and `y`: degrees;
- `type`: `Law`, `EMS` or `Fire`.

Events for a vertex must be in non-decreasing `time` order. Calls with the same `time` are sent one per step, in file order.

### Configuration parameters

| XML path | Member | Units |
|---|---|---|
| `SimParams/deltaT` | `Simulator::deltaT_` | seconds per step. Must equal the input file's clock tick (checked at startup). |
| `SimParams/epochDuration` | `Simulator::epochDuration_` | seconds |
| `SimConfig/maxFiringRate` | `Simulator::maxFiringRate_` | calls per second (an `int`). Sizes the per-call history buffers. |
| `SimConfig/maxEdgesPerVertex` | `AllEdges::maxEdgesPerVertex_` | edges |
| `VerticesParams/RedialP` | `All911Vertices::redialP_` | probability |
| `VerticesParams/AvgDrivingSpeed` | `All911Vertices::avgDrivingSpeed_` | miles per hour |
| `ConnectionsParams/psapsToErase`, `respsToErase` | `Connections911` | counts |

## Output

`registerHistoryVariables()` registers these with the recorder:

- **Recorded once:** `numTrunks`, `numServers`, `droppedCalls` and `receivedCalls`.
- **Recorded every epoch, one variable per vertex `i`:**
  - `BeginTimeHistory_i`, `AnswerTimeHistory_i` and `EndTimeHistory_i`, in steps;
  - `WasAbandonedHistory_i`;
  - `QueueLengthHistory_i`;
  - `UtilizationHistory_i`.

`Connections911` also registers `verticesDeleted`.

For a PSAP, each per-call history entry is one call, finished or abandoned. For a responder, it is one finished response. Calls are recorded when they *finish*, so a call still in progress when the simulation ends is not recorded.

The thesis's Appendix A (Listing A.1) shows an older output format. Its responder end times were computed when a unit's countdown was the call's `duration`. For example, vertex 1's first response there was answered at 266 and ends at 496 = 266 + 230. The current code uses driving time plus on-site time, and the reference output `Testing/RegressionTesting/GoodOutput/Cpu/test-small-911-out.xml` was regenerated for it. So the thesis's responder end times no longer match the current reference output. Its PSAP times still do.

## GPU implementation

`All911Vertices_d.cpp` and `All911Edges_d.cpp` mirror the CPU code. The device structs `All911VerticesDeviceProperties` and `All911EdgesDeviceProperties` hold raw arrays matching the CPU vectors. For example, `vertexQueuesBufferTime_[v][i]` corresponds to `vertexQueues_[v].time()[i]`.

- **`advance911VerticesDevice`** runs one thread per vertex and calls `advanceCALRVerticesDevice`, `advancePSAPVerticesDevice` or `advanceRESPVerticesDevice` depending on the type.
- **`maybeTakeCallFromEdge`** is the communication phase, with one thread per vertex.
- The vertex queues and serving-call arrays are copied between host and device in `copyToDevice()` and `copyFromDevice()`. Each epoch's input calls are copied in `copyEpochInputsToDevice()`.

Known differences from the CPU:

- **Redial randomness:** the GPU uses the noise buffer (one value per Caller Region per step), while the CPU uses `initRNG`. The two builds take different redial decisions, so when calls are dropped their results differ. This is expected.
- **Driving time** is computed in `BGFLOAT` on the GPU and in `double` on the CPU (see [Driving time](#driving-time), [#982]).
- **No topology changes:** `Connections911::updateConnections()` is CPU only ([#981]).

## Limitations

These are the current limitations of the NG911 implementation that a developer should know about. Behavior that would change the simulation is tracked in GitHub issues.

**Expected CPU/GPU differences.**

- The CPU and GPU use different random number streams for redial decisions, so their results diverge whenever calls are dropped.
- The GPU computes driving time in single precision, so a countdown can differ from the CPU's by one step ([#982]).

**Time units.** Input times are used as simulation steps without conversion, so the input file's clock tick may not be the same as `deltaT`. For now, a fatal error at startup enforces this. Converting input times and the driving time to steps is [#974].

**Open issues:**

| Issue | Summary |
|---|---|
| [#974] | Decide input time units, and convert input times and `driveTime` to steps. |
| [#975] | The closest responder is chosen by distance in degrees, but driving time uses miles. |
| [#976] | Calls with zero duration, or a zero responder countdown, never finish. |
| [#977] | `busyServers_` may undercount servers assigned in the same step. |
| [#978] | Dispatch orders blocked by a full responder queue are recounted as dropped, and can be overwritten. |
| [#979] | A Caller Region queue can overflow when calls carry over between epochs. |
| [#980] | `CallCircularBuffer` has no unit tests of its own. |
| [#981] | `Connections911::updateConnections()` (PSAP and responder removal) runs on CPU builds only. |
| [#982] | Compute the GPU driving time in `double`, to match the CPU. |
| [#983] | Long runs slow down with each epoch (`XmlRecorder` history copying suspected). |
| [#984] | Implement `updateConnections()` to remove specified vertices after any epoch. |
| [#956] | Unit tests for `All911Vertices`. |
| [#962] | Regenerate the GPU reference output for `test-small-911`. |

---

[<< Go back to the Developer Documentation page](index.md)

[#956]: https://github.com/UWB-Biocomputing/Graphitti/issues/956
[#962]: https://github.com/UWB-Biocomputing/Graphitti/issues/962
[#974]: https://github.com/UWB-Biocomputing/Graphitti/issues/974
[#975]: https://github.com/UWB-Biocomputing/Graphitti/issues/975
[#976]: https://github.com/UWB-Biocomputing/Graphitti/issues/976
[#977]: https://github.com/UWB-Biocomputing/Graphitti/issues/977
[#978]: https://github.com/UWB-Biocomputing/Graphitti/issues/978
[#979]: https://github.com/UWB-Biocomputing/Graphitti/issues/979
[#980]: https://github.com/UWB-Biocomputing/Graphitti/issues/980
[#981]: https://github.com/UWB-Biocomputing/Graphitti/issues/981
[#982]: https://github.com/UWB-Biocomputing/Graphitti/issues/982
[#983]: https://github.com/UWB-Biocomputing/Graphitti/issues/983
[#984]: https://github.com/UWB-Biocomputing/Graphitti/issues/984
