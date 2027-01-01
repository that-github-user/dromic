#!/bin/bash
# Checks the proofs in this folder with both checkers of AnTT, on Linux.
#
#   bash check.sh RATTLE [WORK]
#
# RATTLE is a clone of https://github.com/anthropics/rattle in whose folder antt
# `cargo build --release -p antt -p antt-core` has been run. If the two programs
# are in another folder than RATTLE/antt/target/release, set ANTT_BIN to it.
# WORK is a folder for the checked files (about 6 GB). It must be new or empty,
# and a temporary one is used if it is left out.
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,10p' "$0"; exit 2; }
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
rattle=$(cd "$1" && pwd)
bin=${ANTT_BIN:-$rattle/antt/target/release}
if [ $# -ge 2 ]; then mkdir -p "$2"; work=$(cd "$2" && pwd); else work=$(mktemp -d); fi
[ -x "$bin/antt" ] && [ -x "$bin/antt-core" ] || { echo "no antt and antt-core in $bin: build them first"; exit 2; }
[ -z "$(ls -A "$work")" ] || { echo "$work is not empty"; exit 2; }

mkdir "$work/project" "$work/checked"
cp -r "$here/src" "$work/project/src"
sed "s|RATTLE|$rattle|" "$here/antt-project.template.json" > "$work/project/antt-project.json"

echo "== first checker, from an empty cache"
(cd "$work/project" && ANTT_CACHE_DIR="$work/checked" "$bin/antt" check src)

echo "== second checker, every item again"
show=()
for name in theorem_1_rate theorem_1_critical theorem_1a theorem_1b one_crossing \
    theorem_2_three theorem_2_two theorem_6a theorem_6b proposition_7; do
  show+=(--show "crossings.Main.$name")
done
for name in proposition_1a proposition_1b proposition_1c theorem_2_one theorem_2 theorem_2c \
    corollary_3 theorem_4a theorem_4b theorem_4c theorem_5 \
    lemma_6_limit limit_at_sample radius_prolate theorem_8a coordinates meridian_length theorem_8b \
    theorem_9 theorem_9_small; do
  show+=(--show "crossings.Results.$name")
done
show+=(--show crossings.Limit.lemma_6 --show crossings.Theory.theorem_7)
for name in Nearby.reach Nearby.only_point Merged.merged Step.certified_step Smallstep.certified_step_small \
    Noformula.no_closed_form Noformula.constants_admitted Coordinatesfree.no_formula Equations.crossing_equations \
    Multivalued.inverse Multivalued.real_crossings Multivalued.cosine_enough Multivalued.monodromy \
    Multivalued.transcendental \
    Independent.independent Arithmetic.loxodrome_point Arithmetic.contact Arithmetic.transcendental_crossing \
    Arithmetic.circle_by_points Arithmetic.circle_by_azimuth Arithmetic.bearing \
    Motion.motion_of_crossing Motion.motion_of_geodesic Motion.motion_of_loxodrome \
    Motion.geodesic_lever Motion.motion_of_length Levers.loxodrome_lever Levers.loxodrome_length Link.is_geodesic Safe.safe_range \
    Orders.orders Orders.distance_slope Orders.nth_order Orders.numerator_contact Orders.no_smaller \
    Geodesicpair.real_geodesic Geodesicpair.longitude_increases Geodesicpair.center_exists Geodesicpair.step_exists \
    Geodesicpair.four_places Geodesicpair.one_geodesic Geodesicpair.two_geodesics \
    Twogeodesics.near_crossing Twogeodesics.two_samples Twogeodesics.from_the_equator Twogeodesics.from_the_starts \
    Geodesiclattice.one_for_each Geodesiclattice.no_other Geodesiclattice.one_label \
    Passes.passes Passes.next_pass Passgain.pass_gain \
    Separation.separation Separation.closest_by_length Separation.half_revolution_at_least Separation.closest_to_midpoints \
    Twoloxodromes.both_meet Twoloxodromes.no_other Twoloxodromes.has_latitude Twoloxodromes.conformal_way \
    Twoloxodromes.smallest_sum Twoloxodromes.smallest_on_parallel Twoloxodromes.six_terms \
    Firstvariation.first_variation Footongeodesic.slope \
    Footscale.scale_of_foot Footscale.scale_on_sphere Footscale.slope_of_longitudes Loxodromefoot.slope Loxodromefoot.bound Footrate.foot_rate \
    Spherefoot.d_nearness Spherefoot.increases Spherefoot.nearest \
    Shortest.shortest_path Shortest.shortest_ways \
    Twocandidates.two_candidates Twocandidates.any_curve Twocandidates.closest_of_two Twocandidates.next_latitude \
    Halfrevolution.half_revolution_turn Halfrevolution.half_revolution_ahead Halfrevolution.half_revolution_behind \
    Exceptions.half_revolution_exceptions \
    Halfrevolution.next_pieces Halfrevolution.next_revolution \
    Oneevaluation.one_evaluation \
    Guesserror.error_of_a_guess Guesserror.guess_proves_a_crossing Guesserror.sheet_from_a_vertex \
    Hidden.hidden Decision.decision \
    Flat.flat_equation Flat.flat_first_sheet Flat.flat_arriving_side Flat.flat_symmetry Flat.flat_halves Flat.flat_dip \
    Flat.flat_dip_wide \
    Nearcircle.image_of_a_geodesic Nearcircle.curvature_by_start Nearcircle.curvature_attained \
    Nearcircle.near_a_great_circle Nearcircle.stays_above Nearcircle.segments_apart \
    Bothkinds.one_common_point Bothkinds.no_common_point_beyond Bothkinds.no_common_point_same_sign \
    Bothkinds.no_common_point_dry Bothkinds.rates_on_the_sphere Bothkinds.third_rate \
    Flatdecision.flat_single Flatdecision.flat_near Flatdecision.flat_first Flatdecision.flat_decision \
    Flatdecision.flat_vertex Accepted.accepted_step \
    Nextchoice.next_choice_a Nextchoice.next_choice_b Nextchoice.next_choice_a_straight \
    Nextchoice.next_choice_b_straight Nextchoice.turning_points Nextchoice.never_turns \
    Nextchoice.next_on_piece; do
  show+=(--show "crossings.$name")
done
"$bin/antt-core" --kernel proved -j 2 --allow-native-ext nat --hashes \
  --allow-axioms Prim.Axiom.ac,Prim.Axiom.lem,coded.Choice.eps \
  "${show[@]}" "$work/checked" > "$work/second.txt"
grep "^checked:\|hash of the statement\|it rests on\|^passed" "$work/second.txt"
echo "The full report of the second checker is in $work/second.txt"
