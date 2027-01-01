-------------------- MODULE BackgroundJobTestGen --------------------
EXTENDS BackgroundJobStateMachine

(*
 * Counterexample-guided test case generator driven by TLC.
 *
 * Tracks lightweight milestone flags alongside the exact `BackgroundJobStateMachine`
 * transitions. Each `GoalNotReached_*` predicate is passed to TLC as an INVARIANT:
 * TLC uses BFS to synthesize the shortest mathematically valid execution trace
 * reaching each target scenario and dumps the trace via `-dumpTrace json`.
 *)

VARIABLE milestones

genVars == <<vars, milestones>>

GenInit ==
  /\ Init
  /\ milestones = [
       sawMediaLoss |-> FALSE,
       sawCachedDoneWhileEjected |-> FALSE,
       sawPause |-> FALSE,
       sawCrashWhilePaused |-> FALSE,
       sawCrashWhileProcessing |-> FALSE,
       sawTransientRetry |-> FALSE,
       sawFatalFail |-> FALSE
     ]

GenNext ==
  /\ Next
  /\ milestones' = [
       sawMediaLoss |-> milestones.sawMediaLoss \/ (jobState' = "WAITING_FOR_MEDIA"),
       sawCachedDoneWhileEjected |-> milestones.sawCachedDoneWhileEjected
         \/ (jobState = "WAITING_FOR_MEDIA" /\ mediaAvailable = FALSE
             /\ \E t \in Tasks \ MediaTaskSet : taskState[t] = "processing" /\ taskState'[t] = "completed"),
       sawPause |-> milestones.sawPause \/ (jobState' = "PAUSED"),
       sawCrashWhilePaused |-> milestones.sawCrashWhilePaused
         \/ (jobState = "PAUSED" /\ swAlive = TRUE /\ swAlive' = FALSE),
       sawCrashWhileProcessing |-> milestones.sawCrashWhileProcessing
         \/ (ProcessingTasks /= {} /\ swAlive = TRUE /\ swAlive' = FALSE),
       sawTransientRetry |-> milestones.sawTransientRetry
         \/ (\E t \in Tasks : taskState[t] = "processing" /\ taskState'[t] = "queued" /\ attempts'[t] = attempts[t] + 1),
       sawFatalFail |-> milestones.sawFatalFail
         \/ (\E t \in Tasks : taskState[t] = "processing" /\ taskState'[t] = "failed" /\ attempts'[t] = 1)
     ]

GenSpec == GenInit /\ [][GenNext]_genVars

-----------------------------------------------------------------------------
(* Negated coverage goals — TLC violates each to synthesize a concrete test trace *)

GoalNotReached_MediaEjectAndResume ==
  ~( /\ milestones.sawMediaLoss
     /\ milestones.sawCachedDoneWhileEjected
     /\ jobState = "COMPLETED"
     /\ \A t \in Tasks : taskState[t] = "completed" /\ attempts[t] = 0 )

GoalNotReached_PauseSurvivesCrashAndResumes ==
  ~( /\ milestones.sawPause
     /\ milestones.sawCrashWhilePaused
     /\ swAlive = TRUE
     /\ jobState = "COMPLETED"
     /\ \A t \in Tasks : taskState[t] = "completed" )

GoalNotReached_CrashReclaimsLease ==
  ~( /\ milestones.sawCrashWhileProcessing
     /\ swAlive = TRUE
     /\ jobState = "COMPLETED"
     /\ \A t \in Tasks : taskState[t] = "completed" /\ attempts[t] = 0 )

GoalNotReached_TransientRetrySucceeds ==
  ~( /\ milestones.sawTransientRetry
     /\ jobState = "COMPLETED"
     /\ FailedTasks = {}
     /\ \A t \in Tasks : taskState[t] = "completed" )

GoalNotReached_FatalIsolatesSibling ==
  ~( /\ milestones.sawFatalFail
     /\ jobState = "COMPLETED"
     /\ Cardinality(FailedTasks) = 1
     /\ Cardinality(CompletedTasks) = Cardinality(Tasks) - 1 )

GoalNotReached_CancelFromWaitingForMedia ==
  ~( /\ milestones.sawMediaLoss
     /\ jobState = "CANCELLED"
     /\ CancelledTasks /= {} )

=============================================================================
