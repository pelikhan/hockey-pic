---- MODULE BackgroundJobTestGen_TTrace_1798824546 ----
EXTENDS Sequences, TLCExt, Toolbox, BackgroundJobTestGen, Naturals, TLC

_expression ==
    LET BackgroundJobTestGen_TEExpression == INSTANCE BackgroundJobTestGen_TEExpression
    IN BackgroundJobTestGen_TEExpression!expression
----

_trace ==
    LET BackgroundJobTestGen_TETrace == INSTANCE BackgroundJobTestGen_TETrace
    IN BackgroundJobTestGen_TETrace!trace
----

_inv ==
    ~(
        TLCGet("level") = Len(_TETrace)
        /\
        taskState = ([t1 |-> "completed", t2 |-> "completed", t3 |-> "completed"])
        /\
        jobState = ("COMPLETED")
        /\
        swAlive = (TRUE)
        /\
        mediaAvailable = (TRUE)
        /\
        milestones = ([sawMediaLoss |-> TRUE, sawCachedDoneWhileEjected |-> TRUE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE])
        /\
        attempts = ([t1 |-> 0, t2 |-> 0, t3 |-> 0])
    )
----

_init ==
    /\ jobState = _TETrace[1].jobState
    /\ mediaAvailable = _TETrace[1].mediaAvailable
    /\ milestones = _TETrace[1].milestones
    /\ taskState = _TETrace[1].taskState
    /\ swAlive = _TETrace[1].swAlive
    /\ attempts = _TETrace[1].attempts
----

_next ==
    /\ \E i,j \in DOMAIN _TETrace:
        /\ \/ /\ j = i + 1
              /\ i = TLCGet("level")
        /\ jobState  = _TETrace[i].jobState
        /\ jobState' = _TETrace[j].jobState
        /\ mediaAvailable  = _TETrace[i].mediaAvailable
        /\ mediaAvailable' = _TETrace[j].mediaAvailable
        /\ milestones  = _TETrace[i].milestones
        /\ milestones' = _TETrace[j].milestones
        /\ taskState  = _TETrace[i].taskState
        /\ taskState' = _TETrace[j].taskState
        /\ swAlive  = _TETrace[i].swAlive
        /\ swAlive' = _TETrace[j].swAlive
        /\ attempts  = _TETrace[i].attempts
        /\ attempts' = _TETrace[j].attempts

\* Uncomment the ASSUME below to write the states of the error trace
\* to the given file in Json format. Note that you can pass any tuple
\* to `JsonSerialize`. For example, a sub-sequence of _TETrace.
    \* ASSUME
    \*     LET J == INSTANCE Json
    \*         IN J!JsonSerialize("BackgroundJobTestGen_TTrace_1798824546.json", _TETrace)

=============================================================================

 Note that you can extract this module `BackgroundJobTestGen_TEExpression`
  to a dedicated file to reuse `expression` (the module in the 
  dedicated `BackgroundJobTestGen_TEExpression.tla` file takes precedence 
  over the module `BackgroundJobTestGen_TEExpression` below).

---- MODULE BackgroundJobTestGen_TEExpression ----
EXTENDS Sequences, TLCExt, Toolbox, BackgroundJobTestGen, Naturals, TLC

expression == 
    [
        \* To hide variables of the `BackgroundJobTestGen` spec from the error trace,
        \* remove the variables below.  The trace will be written in the order
        \* of the fields of this record.
        jobState |-> jobState
        ,mediaAvailable |-> mediaAvailable
        ,milestones |-> milestones
        ,taskState |-> taskState
        ,swAlive |-> swAlive
        ,attempts |-> attempts
        
        \* Put additional constant-, state-, and action-level expressions here:
        \* ,_stateNumber |-> _TEPosition
        \* ,_jobStateUnchanged |-> jobState = jobState'
        
        \* Format the `jobState` variable as Json value.
        \* ,_jobStateJson |->
        \*     LET J == INSTANCE Json
        \*     IN J!ToJson(jobState)
        
        \* Lastly, you may build expressions over arbitrary sets of states by
        \* leveraging the _TETrace operator.  For example, this is how to
        \* count the number of times a spec variable changed up to the current
        \* state in the trace.
        \* ,_jobStateModCount |->
        \*     LET F[s \in DOMAIN _TETrace] ==
        \*         IF s = 1 THEN 0
        \*         ELSE IF _TETrace[s].jobState # _TETrace[s-1].jobState
        \*             THEN 1 + F[s-1] ELSE F[s-1]
        \*     IN F[_TEPosition - 1]
    ]

=============================================================================



Parsing and semantic processing can take forever if the trace below is long.
 In this case, it is advised to uncomment the module below to deserialize the
 trace from a generated binary file.

\*
\*---- MODULE BackgroundJobTestGen_TETrace ----
\*EXTENDS IOUtils, BackgroundJobTestGen, TLC
\*
\*trace == IODeserialize("BackgroundJobTestGen_TTrace_1798824546.bin", TRUE)
\*
\*=============================================================================
\*

---- MODULE BackgroundJobTestGen_TETrace ----
EXTENDS BackgroundJobTestGen, TLC

trace == 
    <<
    ([taskState |-> [t1 |-> "queued", t2 |-> "queued", t3 |-> "queued"],jobState |-> "QUEUED",swAlive |-> TRUE,mediaAvailable |-> TRUE,milestones |-> [sawMediaLoss |-> FALSE, sawCachedDoneWhileEjected |-> FALSE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "queued", t2 |-> "queued", t3 |-> "queued"],jobState |-> "RUNNING",swAlive |-> TRUE,mediaAvailable |-> TRUE,milestones |-> [sawMediaLoss |-> FALSE, sawCachedDoneWhileEjected |-> FALSE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "processing", t2 |-> "queued", t3 |-> "queued"],jobState |-> "RUNNING",swAlive |-> TRUE,mediaAvailable |-> TRUE,milestones |-> [sawMediaLoss |-> FALSE, sawCachedDoneWhileEjected |-> FALSE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "completed", t2 |-> "queued", t3 |-> "queued"],jobState |-> "RUNNING",swAlive |-> TRUE,mediaAvailable |-> TRUE,milestones |-> [sawMediaLoss |-> FALSE, sawCachedDoneWhileEjected |-> FALSE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "completed", t2 |-> "processing", t3 |-> "queued"],jobState |-> "RUNNING",swAlive |-> TRUE,mediaAvailable |-> TRUE,milestones |-> [sawMediaLoss |-> FALSE, sawCachedDoneWhileEjected |-> FALSE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "completed", t2 |-> "processing", t3 |-> "processing"],jobState |-> "RUNNING",swAlive |-> TRUE,mediaAvailable |-> TRUE,milestones |-> [sawMediaLoss |-> FALSE, sawCachedDoneWhileEjected |-> FALSE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "completed", t2 |-> "processing", t3 |-> "processing"],jobState |-> "RUNNING",swAlive |-> TRUE,mediaAvailable |-> FALSE,milestones |-> [sawMediaLoss |-> FALSE, sawCachedDoneWhileEjected |-> FALSE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "completed", t2 |-> "queued", t3 |-> "processing"],jobState |-> "WAITING_FOR_MEDIA",swAlive |-> TRUE,mediaAvailable |-> FALSE,milestones |-> [sawMediaLoss |-> TRUE, sawCachedDoneWhileEjected |-> FALSE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "completed", t2 |-> "queued", t3 |-> "completed"],jobState |-> "WAITING_FOR_MEDIA",swAlive |-> TRUE,mediaAvailable |-> FALSE,milestones |-> [sawMediaLoss |-> TRUE, sawCachedDoneWhileEjected |-> TRUE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "completed", t2 |-> "queued", t3 |-> "completed"],jobState |-> "WAITING_FOR_MEDIA",swAlive |-> TRUE,mediaAvailable |-> TRUE,milestones |-> [sawMediaLoss |-> TRUE, sawCachedDoneWhileEjected |-> TRUE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "completed", t2 |-> "queued", t3 |-> "completed"],jobState |-> "RUNNING",swAlive |-> TRUE,mediaAvailable |-> TRUE,milestones |-> [sawMediaLoss |-> TRUE, sawCachedDoneWhileEjected |-> TRUE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "completed", t2 |-> "processing", t3 |-> "completed"],jobState |-> "RUNNING",swAlive |-> TRUE,mediaAvailable |-> TRUE,milestones |-> [sawMediaLoss |-> TRUE, sawCachedDoneWhileEjected |-> TRUE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "completed", t2 |-> "completed", t3 |-> "completed"],jobState |-> "RUNNING",swAlive |-> TRUE,mediaAvailable |-> TRUE,milestones |-> [sawMediaLoss |-> TRUE, sawCachedDoneWhileEjected |-> TRUE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]]),
    ([taskState |-> [t1 |-> "completed", t2 |-> "completed", t3 |-> "completed"],jobState |-> "COMPLETED",swAlive |-> TRUE,mediaAvailable |-> TRUE,milestones |-> [sawMediaLoss |-> TRUE, sawCachedDoneWhileEjected |-> TRUE, sawPause |-> FALSE, sawCrashWhilePaused |-> FALSE, sawCrashWhileProcessing |-> FALSE, sawTransientRetry |-> FALSE, sawFatalFail |-> FALSE],attempts |-> [t1 |-> 0, t2 |-> 0, t3 |-> 0]])
    >>
----


=============================================================================

---- CONFIG BackgroundJobTestGen_TTrace_1798824546 ----
CONSTANTS
    Tasks = { "t1" , "t2" , "t3" }
    MaxAttempts = 2
    MediaTaskSet = { "t1" , "t2" }

INVARIANT
    _inv

CHECK_DEADLOCK
    \* CHECK_DEADLOCK off because of PROPERTY or INVARIANT above.
    FALSE

INIT
    _init

NEXT
    _next

CONSTANT
    _TETrace <- _trace

ALIAS
    _expression
=============================================================================
\* Generated on Fri Jan 01 09:29:06 PST 2027