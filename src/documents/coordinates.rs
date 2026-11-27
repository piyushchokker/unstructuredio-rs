//! Coordinate systems used to describe document element geometry.

use std::fmt;

/// A coordinate extent that preserves whether its source value was integral.
#[derive(Clone, Copy, Debug)]
pub enum Dimension {
    /// A nonnegative or negative integral extent.
    Signed(i64),
    /// A nonnegative integral extent larger than `i64::MAX`.
    Unsigned(u64),
    /// A floating-point extent.
    Float(f64),
}

impl Dimension {
    /// Convert the extent to the floating-point value used by geometry math.
    pub fn as_f64(self) -> f64 {
        match self {
            Self::Signed(value) => value as f64,
            Self::Unsigned(value) => value as f64,
            Self::Float(value) => value,
        }
    }

    pub(crate) fn to_json_value(self) -> serde_json::Value {
        let number = match self {
            Self::Signed(value) => Some(serde_json::Number::from(value)),
            Self::Unsigned(value) => Some(serde_json::Number::from(value)),
            Self::Float(value) => serde_json::Number::from_f64(value),
        };
        number.map_or(serde_json::Value::Null, serde_json::Value::Number)
    }
}

impl PartialEq for Dimension {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Signed(left), Self::Signed(right)) => left == right,
            (Self::Unsigned(left), Self::Unsigned(right)) => left == right,
            (Self::Signed(left), Self::Unsigned(right))
            | (Self::Unsigned(right), Self::Signed(left)) => left >= 0 && left as u64 == right,
            (Self::Float(left), Self::Float(right)) => left == right,
            (Self::Signed(integer), Self::Float(float))
            | (Self::Float(float), Self::Signed(integer)) => {
                float.is_finite()
                    && float.fract() == 0.0
                    && float >= i64::MIN as f64
                    && float < -(i64::MIN as f64)
                    && float as i64 == integer
                    && (float as i64) as f64 == float
            }
            (Self::Unsigned(integer), Self::Float(float))
            | (Self::Float(float), Self::Unsigned(integer)) => {
                float.is_finite()
                    && float.fract() == 0.0
                    && float >= 0.0
                    && float < u64::MAX as f64
                    && float as u64 == integer
                    && (float as u64) as f64 == float
            }
        }
    }
}

macro_rules! impl_dimension_from {
    ($($type:ty),* $(,)?) => {
        $(impl From<$type> for Dimension {
            fn from(value: $type) -> Self {
                Self::Signed(value as i64)
            }
        })*
    };
}

impl_dimension_from!(i8, i16, i32, i64, isize);

macro_rules! impl_unsigned_dimension_from {
    ($($type:ty),* $(,)?) => {
        $(impl From<$type> for Dimension {
            fn from(value: $type) -> Self {
                Self::Unsigned(value as u64)
            }
        })*
    };
}

impl_unsigned_dimension_from!(u8, u16, u32, u64, usize);

impl From<f64> for Dimension {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

/// Whether an axis grows toward or away from the top-left origin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Orientation {
    /// Origin at the top left; y increases downward.
    Screen,
    /// Origin at the bottom left; y increases upward.
    Cartesian,
}

impl Orientation {
    const fn signs(self) -> (f64, f64) {
        match self {
            Self::Screen => (1.0, -1.0),
            Self::Cartesian => (1.0, 1.0),
        }
    }
}

/// The concrete coordinate plane, including its identity for equality.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoordinateSystem {
    /// A finite plane with Cartesian orientation.
    Plane {
        width: Dimension,
        height: Dimension,
        orientation: Orientation,
    },
    /// A normalized plane with each axis in the range 0 to 1.
    Relative,
    /// A pixel plane whose origin is at the top left.
    Pixel { width: Dimension, height: Dimension },
    /// A point plane whose origin is at the bottom left.
    Point { width: Dimension, height: Dimension },
}

/// Errors raised while converting coordinates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CoordinateError {
    /// A source axis has zero extent and therefore cannot be normalized.
    ZeroExtent,
}

impl fmt::Display for CoordinateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroExtent => f.write_str("cannot convert coordinates with a zero extent"),
        }
    }
}

impl std::error::Error for CoordinateError {}

impl CoordinateSystem {
    /// Construct a Cartesian plane.
    pub fn new(width: impl Into<Dimension>, height: impl Into<Dimension>) -> Self {
        Self::Plane {
            width: width.into(),
            height: height.into(),
            orientation: Orientation::Cartesian,
        }
    }

    /// Construct a plane with an explicit axis orientation.
    pub fn with_orientation(
        width: impl Into<Dimension>,
        height: impl Into<Dimension>,
        orientation: Orientation,
    ) -> Self {
        Self::Plane {
            width: width.into(),
            height: height.into(),
            orientation,
        }
    }

    /// Construct a relative coordinate plane.
    pub const fn relative() -> Self {
        Self::Relative
    }

    /// Construct a pixel coordinate plane.
    pub fn pixel(width: impl Into<Dimension>, height: impl Into<Dimension>) -> Self {
        Self::Pixel {
            width: width.into(),
            height: height.into(),
        }
    }

    /// Construct a point coordinate plane.
    pub fn point(width: impl Into<Dimension>, height: impl Into<Dimension>) -> Self {
        Self::Point {
            width: width.into(),
            height: height.into(),
        }
    }

    /// Return the Python-compatible serialized class name.
    pub const fn type_name(self) -> &'static str {
        match self {
            Self::Plane { .. } => "CoordinateSystem",
            Self::Relative => "RelativeCoordinateSystem",
            Self::Pixel { .. } => "PixelSpace",
            Self::Point { .. } => "PointSpace",
        }
    }

    /// Return this system's finite width and height.
    pub fn size(self) -> (f64, f64) {
        self.dimensions()
    }

    fn dimensions(self) -> (f64, f64) {
        match self {
            Self::Plane { width, height, .. }
            | Self::Pixel { width, height }
            | Self::Point { width, height } => (width.as_f64(), height.as_f64()),
            Self::Relative => (1.0, 1.0),
        }
    }

    pub(crate) fn dimensions_as_json(self) -> (serde_json::Value, serde_json::Value) {
        match self {
            Self::Plane { width, height, .. }
            | Self::Pixel { width, height }
            | Self::Point { width, height } => (width.to_json_value(), height.to_json_value()),
            Self::Relative => (serde_json::json!(1), serde_json::json!(1)),
        }
    }

    fn orientation(self) -> Orientation {
        match self {
            Self::Pixel { .. } => Orientation::Screen,
            Self::Plane { orientation, .. } => orientation,
            Self::Relative | Self::Point { .. } => Orientation::Cartesian,
        }
    }

    /// Convert a point from relative coordinates to this system.
    pub fn convert_from_relative(self, x: f64, y: f64) -> (f64, f64) {
        let (width, height) = self.dimensions();
        let (x_orientation, y_orientation) = self.orientation().signs();
        (
            convert_coordinate(x, 1.0, width, x_orientation),
            convert_coordinate(y, 1.0, height, y_orientation),
        )
    }

    /// Convert a point in this system to relative coordinates.
    pub fn convert_to_relative(self, x: f64, y: f64) -> Result<(f64, f64), CoordinateError> {
        let (width, height) = self.dimensions();
        if width == 0.0 || height == 0.0 {
            return Err(CoordinateError::ZeroExtent);
        }
        let (x_orientation, y_orientation) = self.orientation().signs();
        Ok((
            convert_coordinate(x, width, 1.0, x_orientation),
            convert_coordinate(y, height, 1.0, y_orientation),
        ))
    }

    /// Convert a point from this system to another coordinate system.
    pub fn convert_to(
        self,
        new_system: Self,
        x: f64,
        y: f64,
    ) -> Result<(f64, f64), CoordinateError> {
        let (relative_x, relative_y) = self.convert_to_relative(x, y)?;
        Ok(new_system.convert_from_relative(relative_x, relative_y))
    }

    /// Convert multiple points, preserving their order.
    pub fn convert_many(
        self,
        new_system: Self,
        coordinates: &[(f64, f64)],
    ) -> Result<Vec<(f64, f64)>, CoordinateError> {
        coordinates
            .iter()
            .map(|&(x, y)| self.convert_to(new_system, x, y))
            .collect()
    }
}

/// Convert one coordinate along an axis using a linear transformation.
pub fn convert_coordinate(old_t: f64, old_t_max: f64, new_t_max: f64, orientation: f64) -> f64 {
    ((1.0 - old_t / old_t_max) * (1.0 - orientation) / 2.0
        + old_t / old_t_max * (1.0 + orientation) / 2.0)
        * new_t_max
}
