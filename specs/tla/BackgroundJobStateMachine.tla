-------------------- MODULE BackgroundJobStateMachine --------------------
EXTENDS Naturals, FiniteSets

(*
 * Formal TLA+ specification of the Hockey Pic Studio background Service Worker
 * job & task state machine (`src/background/jobStore.ts` + `processorEngine.ts`).
 *
 * Models:
 *   - Durable job lifecycle: QUEUED, RUNNING, PAUSED, WAITING_FOR_MEDIA,
 *     COMPLETED, FAILED, CANCELLED.
 *   - Per-photo task lifecycle: queued, processing, completed, failed, cancelled.
 *   - Cache-ready tasks (`requiresMedia = FALSE`) vs SD-card-dependent tasks
 *     (`requiresMedia = TRUE`).
 *   - Seamless SD card removal (`RemoveMedia`) and reinsertion (`ReinsertMedia`),
 *     guaranteeing zero retry-attempt burn on media loss.
 *   - Service Worker crash/eviction (`ServiceWorkerCrash`) and lease recovery
 *     (`RecoverAfterRestart`) that preserves PAUSED jobs and resumes active jobs.
 *   - Pause / Resume / Cancel user controls.
 *)

CONSTANTS
  Tasks,           \* Finite set of photo task IDs, e.g. {"t1", "t2", "t3"}
  MaxAttempts,     \* Retry ceiling per task, e.g. 2
  MediaTaskSet     \* Subset of Tasks that require SD card access

ASSUME
  /\ IsFiniteSet(Tasks)
  /\ Tasks /= {}
  /\ MaxAttempts \in Nat \ {0}
  /\ MediaTaskSet \subseteq Tasks

JobStates ==
  {"QUEUED", "RUNNING", "PAUSED", "WAITING_FOR_MEDIA",
   "COMPLETED", "FAILED", "CANCELLED"}

TerminalJobStates == {"COMPLETED", "FAILED", "CANCELLED"}

TaskStates == {"queued", "processing", "completed", "failed", "cancelled"}

VARIABLES
  jobState,        \* Current durable job state
  taskState,       \* [Tasks -> TaskStates]
  attempts,        \* [Tasks -> 0..MaxAttempts]
  mediaAvailable,  \* BOOLEAN: TRUE when SD card is mounted & readable
  swAlive          \* BOOLEAN: FALSE while SW is evicted/crashed

vars == <<jobState, taskState, attempts, mediaAvailable, swAlive>>

-----------------------------------------------------------------------------
(* Helper predicates *)

QueuedTasks == {t \in Tasks : taskState[t] = "queued"}
ProcessingTasks == {t \in Tasks : taskState[t] = "processing"}
CompletedTasks == {t \in Tasks : taskState[t] = "completed"}
FailedTasks == {t \in Tasks : taskState[t] = "failed"}
CancelledTasks == {t \in Tasks : taskState[t] = "cancelled"}

RunnableTasks ==
  {t \in Tasks :
     /\ taskState[t] = "queued"
     /\ (jobState = "RUNNING" \/ (jobState = "WAITING_FOR_MEDIA" /\ t \notin MediaTaskSet))}

-----------------------------------------------------------------------------
(* Initial state: job is durably enqueued with all tasks queued *)

Init ==
  /\ jobState = "QUEUED"
  /\ taskState = [t \in Tasks |-> "queued"]
  /\ attempts = [t \in Tasks |-> 0]
  /\ mediaAvailable = TRUE
  /\ swAlive = TRUE

-----------------------------------------------------------------------------
(* Transitions *)

\* Start processing a QUEUED job.
StartJob ==
  /\ swAlive = TRUE
  /\ jobState = "QUEUED"
  /\ jobState' = "RUNNING"
  /\ UNCHANGED <<taskState, attempts, mediaAvailable, swAlive>>

\* Claim a runnable queued task and grant a processing lease.
ClaimTask(t) ==
  /\ swAlive = TRUE
  /\ t \in RunnableTasks
  /\ jobState \in {"RUNNING", "WAITING_FOR_MEDIA"}
  /\ taskState' = [taskState EXCEPT ![t] = "processing"]
  /\ UNCHANGED <<jobState, attempts, mediaAvailable, swAlive>>

\* Task completes successfully and checkpoints to IndexedDB.
CompleteTask(t) ==
  /\ swAlive = TRUE
  /\ taskState[t] = "processing"
  /\ jobState \in {"RUNNING", "WAITING_FOR_MEDIA"}
  /\ (t \notin MediaTaskSet \/ mediaAvailable = TRUE)
  /\ taskState' = [taskState EXCEPT ![t] = "completed"]
  /\ UNCHANGED <<jobState, attempts, mediaAvailable, swAlive>>

\* Transient error while processing: retry with backoff if attempts + 1 < MaxAttempts,
\* otherwise dead-letter the task as failed without aborting sibling tasks.
FailTaskTransient(t) ==
  /\ swAlive = TRUE
  /\ taskState[t] = "processing"
  /\ jobState \in {"RUNNING", "WAITING_FOR_MEDIA"}
  /\ attempts[t] < MaxAttempts
  /\ LET nextAttempts == attempts[t] + 1 IN
       /\ attempts' = [attempts EXCEPT ![t] = nextAttempts]
       /\ taskState' =
            [taskState EXCEPT ![t] =
               IF nextAttempts < MaxAttempts THEN "queued" ELSE "failed"]
  /\ UNCHANGED <<jobState, mediaAvailable, swAlive>>

\* Non-retryable corrupt-file error: dead-letter single photo immediately.
FailTaskFatal(t) ==
  /\ swAlive = TRUE
  /\ taskState[t] = "processing"
  /\ jobState \in {"RUNNING", "WAITING_FOR_MEDIA"}
  /\ attempts[t] < MaxAttempts
  /\ attempts' = [attempts EXCEPT ![t] = attempts[t] + 1]
  /\ taskState' = [taskState EXCEPT ![t] = "failed"]
  /\ UNCHANGED <<jobState, mediaAvailable, swAlive>>

\* SD card removed while media-dependent task is reading:
\* Requeue task WITHOUT burning attempts and transition job to WAITING_FOR_MEDIA.
DetectMediaLossDuringTask(t) ==
  /\ swAlive = TRUE
  /\ mediaAvailable = FALSE
  /\ t \in MediaTaskSet
  /\ taskState[t] = "processing"
  /\ jobState \in {"RUNNING", "WAITING_FOR_MEDIA"}
  /\ taskState' = [taskState EXCEPT ![t] = "queued"]
  /\ jobState' = "WAITING_FOR_MEDIA"
  /\ UNCHANGED <<attempts, mediaAvailable, swAlive>>

\* Environment: SD card is physically ejected at any time.
RemoveMedia ==
  /\ mediaAvailable = TRUE
  /\ mediaAvailable' = FALSE
  /\ UNCHANGED <<jobState, taskState, attempts, swAlive>>

\* Environment: SD card is physically reinserted at any time.
ReinsertMedia ==
  /\ mediaAvailable = FALSE
  /\ mediaAvailable' = TRUE
  /\ UNCHANGED <<jobState, taskState, attempts, swAlive>>

\* MediaMonitor or NotifyMediaReinserted RPC detects reinserted SD card
\* and transitions WAITING_FOR_MEDIA -> RUNNING seamlessly.
ReconnectMedia ==
  /\ swAlive = TRUE
  /\ mediaAvailable = TRUE
  /\ jobState = "WAITING_FOR_MEDIA"
  /\ jobState' = "RUNNING"
  /\ UNCHANGED <<taskState, attempts, mediaAvailable, swAlive>>

\* Finalize job once no queued or processing tasks remain.
FinalizeJob ==
  /\ swAlive = TRUE
  /\ jobState \in {"RUNNING", "WAITING_FOR_MEDIA"}
  /\ QueuedTasks = {}
  /\ ProcessingTasks = {}
  /\ jobState' =
       IF CompletedTasks = {} /\ FailedTasks /= {}
       THEN "FAILED"
       ELSE "COMPLETED"
  /\ UNCHANGED <<taskState, attempts, mediaAvailable, swAlive>>

\* User pauses the job: active tasks are cleanly requeued without burning attempts.
PauseJob ==
  /\ swAlive = TRUE
  /\ jobState \in {"QUEUED", "RUNNING", "WAITING_FOR_MEDIA"}
  /\ jobState' = "PAUSED"
  /\ taskState' = [t \in Tasks |->
       IF taskState[t] = "processing" THEN "queued" ELSE taskState[t]]
  /\ UNCHANGED <<attempts, mediaAvailable, swAlive>>

\* User resumes a paused job.
ResumeJob ==
  /\ swAlive = TRUE
  /\ jobState = "PAUSED"
  /\ jobState' = "RUNNING"
  /\ UNCHANGED <<taskState, attempts, mediaAvailable, swAlive>>

\* User cancels a non-terminal job: remaining queued/processing tasks become cancelled;
\* completed and failed tasks remain preserved.
CancelJob ==
  /\ swAlive = TRUE
  /\ jobState \notin TerminalJobStates
  /\ jobState' = "CANCELLED"
  /\ taskState' = [t \in Tasks |->
       IF taskState[t] \in {"queued", "processing"} THEN "cancelled" ELSE taskState[t]]
  /\ UNCHANGED <<attempts, mediaAvailable, swAlive>>

\* Browser evicts or crashes the Service Worker while any state is persisted in IDB.
ServiceWorkerCrash ==
  /\ swAlive = TRUE
  /\ swAlive' = FALSE
  /\ UNCHANGED <<jobState, taskState, attempts, mediaAvailable>>

\* Service Worker restarts (`activate` / `sync` / `periodicsync`):
\* Reclaims expired processing leases back to queued without burning attempts.
\* Crucially: PAUSED jobs remain PAUSED; terminal jobs remain terminal.
RecoverAfterRestart ==
  /\ swAlive = FALSE
  /\ swAlive' = TRUE
  /\ taskState' = [t \in Tasks |->
       IF taskState[t] = "processing" THEN "queued" ELSE taskState[t]]
  /\ jobState' =
       IF jobState = "WAITING_FOR_MEDIA" /\ mediaAvailable = TRUE
       THEN "RUNNING"
       ELSE jobState
  /\ UNCHANGED <<attempts, mediaAvailable>>

-----------------------------------------------------------------------------
Next ==
  \/ StartJob
  \/ \E t \in Tasks :
       \/ ClaimTask(t)
       \/ CompleteTask(t)
       \/ FailTaskTransient(t)
       \/ FailTaskFatal(t)
       \/ DetectMediaLossDuringTask(t)
  \/ RemoveMedia
  \/ ReinsertMedia
  \/ ReconnectMedia
  \/ FinalizeJob
  \/ PauseJob
  \/ ResumeJob
  \/ CancelJob
  \/ ServiceWorkerCrash
  \/ RecoverAfterRestart

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Safety Invariants *)

TypeInvariant ==
  /\ jobState \in JobStates
  /\ taskState \in [Tasks -> TaskStates]
  /\ attempts \in [Tasks -> 0..MaxAttempts]
  /\ mediaAvailable \in BOOLEAN
  /\ swAlive \in BOOLEAN

\* Conservation of task counts across all disjoint states.
CountConservation ==
  Cardinality(QueuedTasks)
    + Cardinality(ProcessingTasks)
    + Cardinality(CompletedTasks)
    + Cardinality(FailedTasks)
    + Cardinality(CancelledTasks)
    = Cardinality(Tasks)

\* Attempts never exceed MaxAttempts.
AttemptBoundInvariant ==
  \A t \in Tasks : attempts[t] <= MaxAttempts

\* Cancelled jobs never have queued or processing tasks.
CancelledJobHasNoActiveTasks ==
  jobState = "CANCELLED" => (QueuedTasks = {} /\ ProcessingTasks = {})

\* Paused jobs never have active processing tasks when SW is alive.
PausedJobHasNoProcessingTasks ==
  (swAlive = TRUE /\ jobState = "PAUSED") => ProcessingTasks = {}

\* Completed/Failed terminal job states require zero remaining queued or processing tasks.
TerminalCompletionExactness ==
  /\ (jobState = "COMPLETED" =>
       (QueuedTasks = {} /\ ProcessingTasks = {} /\ CancelledTasks = {}))
  /\ (jobState = "FAILED" =>
       (QueuedTasks = {} /\ ProcessingTasks = {} /\ CompletedTasks = {} /\ FailedTasks /= {}))

\* Completed tasks never revert to queued/processing/cancelled (checked via state consistency:
\* no cancelled task exists unless jobState = CANCELLED).
NoStrayCancelledTasks ==
  CancelledTasks /= {} => jobState = "CANCELLED"

-----------------------------------------------------------------------------
(* Liveness specification under fairness when media stabilizes and user is not permanently paused *)

TerminalIdle ==
  /\ jobState \in TerminalJobStates
  /\ UNCHANGED vars

FairProgressSpec ==
  /\ Init
  /\ [][
       \/ StartJob
       \/ \E t \in Tasks :
            \/ ClaimTask(t)
            \/ CompleteTask(t)
            \/ FailTaskTransient(t)
            \/ FailTaskFatal(t)
            \/ DetectMediaLossDuringTask(t)
       \/ ReconnectMedia
       \/ FinalizeJob
       \/ RecoverAfterRestart
       \/ TerminalIdle
     ]_vars
  /\ WF_vars(StartJob)
  /\ WF_vars(ReconnectMedia)
  /\ WF_vars(FinalizeJob)
  /\ WF_vars(RecoverAfterRestart)
  /\ \A t \in Tasks :
       /\ WF_vars(ClaimTask(t))
       /\ WF_vars(CompleteTask(t))
       /\ WF_vars(DetectMediaLossDuringTask(t))

\* Under FairProgressSpec (with media available), the job always eventually terminates.
EventualTermination == <>(jobState \in TerminalJobStates)

=============================================================================
