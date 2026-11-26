//! How much world one picture may show. Steps are cheap on the GPU, so without a limit on distance
//! a fast shot crosses the map between two pictures.

/// A longer frame is a stall, and the world does not catch up on it: that is what makes things jump.
pub const LONGEST_FRAME: f64 = 1.0 / 30.0;
/// Nothing appears to move faster than this. Time slows down to hold it, so a shot can be followed.
pub const MAX_SCREEN_SPEED: f64 = 10.0;
/// World time per real second while a fission or fusion burst is on and its slow motion is wanted.
pub const BURST_RATE: f64 = 2e-5;
/// In slow motion a step lasts at most this share of a real second's world time, so that the world
/// moves on at about this many steps a second rather than jumping once every few seconds. It
/// follows the time-rate setting, never the frame time.
pub const SLOW_STEPS_PER_SECOND: f64 = 120.0;
/// The most steps one frame may queue, however cheap they look.
const MOST_STEPS: f64 = 4000.0;

/// How far anything may move during a frame of this length, in metres.
pub fn frame_travel(wall: f64) -> f64 {
    MAX_SCREEN_SPEED * wall.min(LONGEST_FRAME)
}

/// World time one frame should cover at this time rate, given the fastest thing around.
pub fn frame_goal(wall: f64, rate: f64, fastest: f64) -> f64 {
    let goal = wall.min(LONGEST_FRAME) * rate;
    if fastest > 0.0 { goal.min(frame_travel(wall) / fastest) } else { goal }
}

/// The longest step at this many seconds of world time per real second.
pub fn step_cap(rate: f64) -> f64 {
    rate / SLOW_STEPS_PER_SECOND
}

/// What a step is taken to cost. Steps get about ten times dearer the moment something flies, and
/// planning with the old figure queues far too many, so bad news counts at once and good news slowly.
pub fn step_cost(estimate: f64, measured: f64) -> f64 {
    if measured > estimate { measured } else { estimate + (measured - estimate) * 0.1 }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FramePlan {
    pub steps: u32,
    /// World time to cover, counting what the last frames left behind.
    pub goal: f64,
    pub max_travel: f64,
}

/// Steps for one frame: as many as fit it, and none while a step already ran ahead of the clock.
/// `free_dt` is the step the solver chooses, `step_ms` what a step has been costing, `owed` what
/// `left_over` said last frame. Only the number of steps comes from here: their length is up to
/// the solver, so that frame times cannot change what happens in the world.
pub fn plan_frame(wall: f64, rate: f64, fastest: f64, free_dt: f64, step_ms: f64, owed: f64) -> FramePlan {
    let wall = wall.min(LONGEST_FRAME);
    let goal = owed + frame_goal(wall, rate, fastest);
    let max_travel = frame_travel(wall);
    if goal <= 0.0 {
        return FramePlan { steps: 0, goal, max_travel };
    }
    let afford = (wall * 0.8 * 1e3 / step_ms.max(1e-3)).clamp(1.0, MOST_STEPS);
    let wanted = (goal / free_dt.max(1e-12)).ceil().max(1.0);
    FramePlan { steps: wanted.min(afford) as u32, goal, max_travel }
}

/// What to carry to the next frame. In extreme slow motion one step outlasts many frames, so a step
/// that ran past the goal is paid back. A world that fell short does not catch up on it.
pub fn left_over(goal: f64, advanced: f64) -> f64 {
    (goal - advanced).min(0.0)
}
