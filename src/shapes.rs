//! Shapes for the brush and the eraser. Everything here is relative to the stamp's centre.

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ShapeKind {
    Circle,
    Square,
    Polygon,
    Star,
}

impl ShapeKind {
    pub const ALL: [(ShapeKind, &'static str); 4] = [
        (ShapeKind::Circle, "Circle"),
        (ShapeKind::Square, "Square"),
        (ShapeKind::Polygon, "Polygon"),
        (ShapeKind::Star, "Star"),
    ];
}

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub kind: ShapeKind,
    /// A polygon's corners or a star's points.
    pub points: u32,
    /// A star's inner radius as a share of the outer one.
    pub inner: f64,
    /// Radians.
    pub angle: f64,
    /// The hole in the middle, as a share of the size. 0 is solid.
    pub hollow: f64,
}

impl Default for Shape {
    fn default() -> Self {
        Shape { kind: ShapeKind::Circle, points: 5, inner: 0.45, angle: 0.0, hollow: 0.0 }
    }
}

impl Shape {
    fn corners(&self) -> u32 {
        match self.kind {
            ShapeKind::Square => 4,
            _ => self.points.max(3),
        }
    }

    /// How far the outline is from the centre in direction `theta` from the first corner.
    fn reach(&self, theta: f64) -> f64 {
        let tau = std::f64::consts::TAU;
        match self.kind {
            ShapeKind::Circle => 1.0,
            ShapeKind::Square | ShapeKind::Polygon | ShapeKind::Star => {
                let sector = tau / self.corners() as f64;
                // Folded into one edge, from a corner to the middle of the side or a star's notch.
                let fold = (theta.rem_euclid(sector) - 0.5 * sector).abs();
                let half = 0.5 * sector;
                let notch = if self.kind == ShapeKind::Star { self.inner } else { half.cos() };
                // Where the ray meets the straight edge from (1, 0) to the notch.
                let (ax, ay) = (notch, 0.0);
                let (bx, by) = (half.cos(), half.sin());
                let (dx, dy) = (bx - ax, by - ay);
                let (c, s) = (fold.cos(), fold.sin());
                let cross = c * dy - s * dx;
                if cross.abs() < 1e-12 { 1.0 } else { (ax * dy - ay * dx) / cross }
            }
        }
    }

    pub fn contains(&self, x: f64, y: f64, radius: f64) -> bool {
        let r = x.hypot(y);
        if r > radius {
            return false;
        }
        let theta = y.atan2(x) - self.angle + self.first_corner();
        let edge = radius * self.reach(theta);
        r <= edge && r >= self.hollow * edge
    }

    /// Squares sit with their sides level when not turned, other shapes point up.
    fn first_corner(&self) -> f64 {
        let half_pi = std::f64::consts::FRAC_PI_2;
        match self.kind {
            ShapeKind::Square => half_pi * 0.5,
            _ => -half_pi,
        }
    }

    /// The outline, for drawing a preview.
    pub fn outline(&self, radius: f64) -> Vec<(f64, f64)> {
        let steps = 180;
        (0..=steps)
            .map(|i| {
                let a = i as f64 / steps as f64 * std::f64::consts::TAU;
                let r = radius * self.reach(a - self.angle + self.first_corner());
                (r * a.cos(), r * a.sin())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_star_has_its_points_and_notches() {
        let star = Shape { kind: ShapeKind::Star, points: 5, inner: 0.4, ..Default::default() };
        // The first point goes straight up, and the notch between two is much closer in.
        assert!(star.contains(0.0, 0.95, 1.0));
        let notch = std::f64::consts::FRAC_PI_2 + std::f64::consts::PI / 5.0;
        assert!(star.contains(0.35 * notch.cos(), 0.35 * notch.sin(), 1.0));
        assert!(!star.contains(0.6 * notch.cos(), 0.6 * notch.sin(), 1.0));
    }

    #[test]
    fn a_square_has_level_sides_and_a_triangle_three_corners() {
        let square = Shape { kind: ShapeKind::Square, ..Default::default() };
        let side = std::f64::consts::FRAC_1_SQRT_2;
        assert!(square.contains(0.98 * side, 0.98 * side, 1.0));
        assert!(square.contains(0.98 * side, 0.0, 1.0));
        assert!(!square.contains(0.8, 0.0, 1.0));
        let triangle = Shape { kind: ShapeKind::Polygon, points: 3, ..Default::default() };
        assert!(triangle.contains(0.0, 0.95, 1.0));
        assert!(!triangle.contains(0.0, -0.6, 1.0));
    }

    #[test]
    fn a_hollow_shape_has_a_hole() {
        let ring = Shape { hollow: 0.5, ..Default::default() };
        assert!(!ring.contains(0.3, 0.0, 1.0));
        assert!(ring.contains(0.7, 0.0, 1.0));
        assert!(!ring.contains(1.1, 0.0, 1.0));
    }

    #[test]
    fn turning_a_shape_turns_it() {
        let quarter = std::f64::consts::FRAC_PI_2;
        let triangle = Shape { kind: ShapeKind::Polygon, points: 3, angle: quarter, ..Default::default() };
        assert!(triangle.contains(-0.95, 0.0, 1.0));
        assert!(!triangle.contains(0.95, 0.0, 1.0));
    }
}
