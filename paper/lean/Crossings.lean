import Crossings.Geodesic
import Crossings.Numbering
import Crossings.Distance
import Crossings.Points
import Crossings.Main
import Crossings.Theorem
import Crossings.Shortest
import Crossings.ArcLength
import Crossings.Curve
import Crossings.Complete
import Crossings.Equator
import Crossings.Karney
import Crossings.Parameter
import Crossings.Ray
import Crossings.Path
import Crossings.Hinge
import Crossings.Calibration
import Crossings.LowerBound
import Crossings.Family
import Crossings.Minimal
import Crossings.Frame
import Crossings.Arcs
import Crossings.Existence
import Crossings.Rays
import Crossings.Segments
import Crossings.Meridian
import Crossings.Longitude
import Crossings.Sturm
import Crossings.Vertex
import Crossings.Bound
import Crossings.Fan
import Crossings.Circles
import Crossings.Reach
import Crossings.Turning
import Crossings.Gain
import Crossings.Excess
import Crossings.Meeting
import Crossings.TwoCircles
import Crossings.Spot
import Crossings.Corner
import Crossings.North
import Crossings.Prolate
import Crossings.Limit
import Crossings.Passes
import Crossings.SmallAngles
import Crossings.Oblate
import Crossings.PolarWay
import Crossings.CloseRays
import Crossings.Nearest
import Crossings.Best
import Crossings.Comparison
import Crossings.Sphere
import Crossings.Program

/-!
# The distance between two crossings of geodesics

The main result is `Crossings.karney_conjecture`, a conjecture of Karney on segments that are the only
shortest paths between their ends. It holds on all ellipsoids of revolution with a flattening `f` in
`-1 ≤ f < 1`, and `Crossings.karney_iff` shows that it is false for all smaller `f`. It follows from
`Crossings.distance_theorem`, a lower bound for the lengths between two crossings of two geodesics. All of
this is proved from the definitions of a geodesic and of the length of a curve.

`Crossings.spacing_theorem` and `Crossings.closest_theorem` are the smallest distance between two crossings
and a test for the closest one. `Crossings.passes_cross` and `Crossings.small_angles` belong to the method
that computes all crossings on an oblate ellipsoid.

The namespace `Crossings.Program` contains the rules by which the package `dromic` decides which passes cross,
which crossing is the closest one, and which one two segments have.

`Crossings.ComparisonSpace.cuts_le_ways` and `Crossings.ComparisonSpace.karney` are the same results for
other surfaces of positive curvature, from Toponogov's comparison theorem on. `README.md` explains the
statements and lists the definitions they use.
-/
