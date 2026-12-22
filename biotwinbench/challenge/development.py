"""Seeded inverse twins of eight OntogenyBench models, in arbitrary model units.

A panel shares latent dynamics but not trajectories. The instrument has a
separate memory across runs. Generation mixes noiseless readouts forwards.
Inversion deconvolves public readings with propagated error bounds and rejects
all panels with more than one compatible parameter tuple.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from math import exp, fsum
from random import Random
from typing import Callable

from ..simulators.development_engine import expression, hill, imprint
from . import Case

_LAYERS = (
    "L0_molecular_machinery", "L1_regulatory_epigenome", "L2_organelles_bioenergetics",
    "L3_cellular_fate_ecm", "L4_organ_systems", "L5_cross_organ_coupling",
)
_MEMORY = (0.09, 0.24, 0.41)
_ERROR = 0.00002


@dataclass(frozen=True)
class _Twin:
    source: str
    layer: int
    model: Callable
    levels: dict
    channels: tuple[str, ...]
    prompt: str
    design: Callable


def _strip(p, x, shortcut=False):
    diffusion, relay, loss = p
    left, right, switch, stop = x
    a, b, e = ([0.] * 9 for _ in range(3))
    for t in range(stop):
        source = [0.] * 9
        source[0 if t < switch else -1] = left if t < switch else right
        if shortcut:
            source = [left * switch / stop] + [0.] * 7 + [right * (stop - switch) / stop]
        aa, bb = [a[0], *a, a[-1]], [b[0], *b, b[-1]]
        for j, (u, v) in enumerate(zip(aa[1:-1], bb[1:-1])):
            e[j] += u / 4
            flux = diffusion * (aa[j] + aa[j + 2] - 2 * u)
            production = source[j] + relay * hill(u, .35) / (1 + v)
            a[j] = u + (flux + production - loss * u) / 4
            b[j] = v + (1.4 * (bb[j] + bb[j + 2] - 2 * v) + .35 * hill(u, .4) - .24 * v) / 4
    return dict(left_exposure=e[1], right_exposure=e[7], total=fsum(a),
                centroid=fsum(i * z for i, z in enumerate(a)) / fsum(a),
                middle_exposure=e[4], inhibitor=fsum(b), has_relay=int(relay > 0))


def _strip_design(rng):
    def arm(switch, stop):
        return [rng.randint(45, 84) / 100, rng.randint(33, 82) / 100, switch, stop]
    return [arm(t, t + 8) for t in (5, 9, 4, 11, 7, 15)], arm(21, 48)


def _folds(p, x, shortcut=False):
    seed, bend, stop, limit = x
    k = [fsum(p) / 3] * 12 if shortcut else [v for v in p for _ in range(4)]
    g, streak = [1.] * 12, [0] * 12
    g[seed] = 0.
    closed_time = [0] * 12
    exposure = 0.
    for t in range(1, stop + 1):
        old = [g[0], *g, g[-1]]
        for j, z in enumerate(old[1:-1]):
            if z == 0:
                continue
            lft, rgt = old[j], old[j + 2]
            n = int(lft == 0) + int(rgt == 0)
            force = k[j] * (1.005 - z) + .12 * (lft + rgt - 2 * z) - (bend + .4 * n) * z
            g[j] += force / 16
            streak[j] = streak[j] + 1 if n and g[j] <= limit else 0
            if streak[j] == 3:
                closed_time[j], g[j] = t, 0.
        exposure += fsum(g) / 16
    return dict(gap=fsum(g), moment=fsum(i * z for i, z in enumerate(g)), exposure=exposure,
                residual=fsum(z * z for z in g), open_count=sum(z > 0 for z in g),
                last_event=max(closed_time), contact_time=sum(closed_time))


def _fold_design(rng):
    rows = [[s, rng.randint(6, 15) / 100, t, .93]
            for s, t in zip([5, 9, 3, 11, 2, 6], [8, 16, 21, 25, 28, 32])]
    return rows, [rng.choice([1, 2, 9, 10]), rng.randint(1, 4) / 1000, 90, rng.choice([.876, .882, .887, .891])]


@lru_cache(maxsize=1024)
def _mark(initial, write, maintenance):
    return imprint((initial, .18, write, maintenance, .06))


def _inheritance(p, x, shortcut=False):
    wm, wp, gain, code = p
    initial_m, initial_p, flow, phase, slot = x
    bit = phase if phase >= 0 else (code >> slot) & 1
    m, f = _mark(initial_m, wm, .84), _mark(initial_p, wp, .94)
    if shortcut:
        m = f = (m + f) / 2

    def arm(b):
        maternal, paternal = expression(b, m, gain)[0], expression(1 - b, f, gain)[0]
        signal = maternal + paternal
        pool, mass, survival, numerator = 4., 90., 1., 0.
        for t in range(1, 17):
            conductance = (.55 + .45 * signal) * (.09 + 1.15 * (t / 16) ** 2)
            incoming = 30 / (1 / conductance + 1 / flow)
            used = .68 * pool
            pool += incoming - used
            mass += .82 * used
            completed = survival * (1 - exp(-.32 * hill(mass, 130) * (t / 16) ** 2))
            numerator += completed * mass
            survival -= completed
        return signal, 1 - survival, numerator / (1 - survival)

    signal, fraction, mean = arm(bit)
    other = arm(1 - bit)[2]
    return dict(signal=signal, completed=fraction, mass=mean, opposite_mass=other,
                contrast=mean - other, phase_code=code, m_mark=m, p_mark=f)


def _inheritance_design(rng):
    def row(phase, slot):
        return [rng.randint(21, 66) / 100, rng.randint(35, 86) / 100,
                rng.randint(62, 150) / 100, phase, slot]
    return [row(v, i // 2) for i, v in enumerate((0, -1, 1, -1, 0, -1))], [.85, .25, rng.randint(183, 250) / 100, 1, -1]


_PERMS = tuple(permutations(range(5)))


def _founders(p, x, shortcut=False, *, moments_only=False):
    rank, bias, escape = p
    perm = _PERMS[rank]
    a = [v / sum(x[:5]) for v in x[:5]]
    b = [x[5 + i] / sum(x[5:]) for i in perm]
    odds = [bias * (2 + i) / 4 for i in range(5)]
    prob = [o / (1 + o) for o in odds]

    def average(w):
        return escape + (1 - escape) * fsum(z * r for z, r in zip(w, prob))

    cov = (1 - escape) ** 2 * fsum(u * v * r * (1 - r) for u, v, r in zip(a, b, prob))
    mean_a, mean_b = average(a), average(b)
    stats = dict(mean_a=mean_a, mean_b=mean_b, covariance=cov)
    if moments_only:
        return stats

    def enumerate_choices(w):
        for mask in product((0, 1), repeat=5):
            s, weight = 0., 1.
            for bit, z, r in zip(mask, w, prob):
                s += z * bit
                weight *= r if bit else 1 - r
            yield escape + (1 - escape) * s, weight

    pair_a = list(enumerate_choices(a))
    pair_b = list(enumerate_choices(b))
    if shortcut:  # break shared ancestry while keeping both marginal laws
        pairs = ((u, v, r * s) for (u, r), (v, s) in product(pair_a, pair_b))
    else:
        pairs = ((u, v, r) for (u, r), (v, _) in zip(pair_a, pair_b))
    joint = list(pairs)
    return dict(mean_a=fsum(u * r for u, _, r in joint), mean_b=fsum(v * r for _, v, r in joint),
                covariance=fsum((u - mean_a) * (v - mean_b) * r for u, v, r in joint),
                discordant=fsum(r for u, v, r in joint if abs(u - v) > .2173),
                both_high=fsum(r for u, v, r in joint if min(u, v) > .6331),
                conditional_b=fsum(v * r for u, v, r in joint if u > .6331)
                / fsum(r for u, _, r in joint if u > .6331), permutation_rank=rank)


def _founder_design(rng):
    rows = [rng.sample(range(1, 15), 10) for _ in range(6)]
    return rows, rng.sample(range(1, 24), 10)


def _branch(p, x, shortcut=False):
    base, wait, resume = p
    schedule = [u for u, n in zip(x[::2], x[1::2]) for _ in range(n)]
    if shortcut:
        schedule = [fsum(schedule) / len(schedule)] * len(schedule)
    laws = [(base + .13 * u, wait * (1 - .55 * u), resume - .21 * u) for u in schedule]
    c, d, terminal = 1., 0., 0.
    for end, pause, restart in laws:
        terminal += end * c
        c, d = 2 * (1 - end - pause) * c + restart * d, pause * c + (1 - restart) * d
    # Retain precisely the 0..7 coefficients, since offspring counts cannot be negative.
    active = delayed = [0., 1.] + [0.] * 6
    for end, pause, restart in reversed(laws):
        square = [fsum(active[i] * active[j - i] for i in range(j + 1)) for j in range(8)]
        active, delayed = (
            [pause * v + (1 - end - pause) * w for v, w in zip(delayed, square)],
            [restart * v + (1 - restart) * w for v, w in zip(active, delayed)],
        )
        active[0] += end
    return dict(cycling=c, delayed=d, terminal=terminal, extinct=active[0],
                singleton=active[1], upper_tail=1 - fsum(active), active_mean=c + d)


def _branch_design(rng):
    rows = [[rng.randint(8, 48) / 100, i, rng.randint(57, 88) / 100, 2, .2, 1] for i in range(1, 7)]
    return rows, [.97, 4, .02, 5, rng.randint(64, 85) / 100, 3]


def _contacts(p, x, shortcut=False):
    stride, delay, feedback = p
    strength, switch, center, stop = x
    if shortcut:
        delay = 0
    history = [[.1] * 7]
    free = [1.] * 7
    committed = [0.] * 7
    for t in range(stop):
        old = history[t]
        delayed = history[max(0, t - delay)]
        nxt = []
        for i, z in enumerate(old):
            exposed = i == (center if t < switch else (center + 1) % 7)
            pressure = delayed[(i - stride) % 7] + delayed[(i + stride) % 7]
            gain = .9 * (.18 + strength * exposed)
            nxt.append(z + (gain * (1 - z) - (.3 + feedback * pressure) * z) / 4)
            allocated = .22 * free[i] * hill(z, .45)
            committed[i] += allocated
            free[i] -= allocated + .12 * free[i] * (1 - z)
        history.append(nxt)
    return dict(committed=fsum(committed), uncommitted=fsum(free),
                weighted=fsum((i + 1) * z for i, z in enumerate(committed)),
                center_free=free[center], neighbor_signal=history[-1][(center + 1) % 7],
                other=7 - fsum(committed + free))


def _contact_design(rng):
    return ([[rng.randint(49, 115) / 100, k, i, 12 + i] for i, k in enumerate([4, 8, 6, 5, 4, 9])],
            [rng.randint(141, 189) / 100, 13, 6, 29])


def _flux(p, x, shortcut=False):
    conductance, leak, utilization = p
    q1, q2, delta, switch, stop = x
    pool, tissue, reserve, lost, total, peak = 4., 84., 6., 0., 0., 0.
    for t in range(stop):
        m, f = (q1, q2) if t < switch else (q2, q1)
        supply = delta / (1 / conductance + 1 / m + 1 / (.7 * f))
        use = utilization * pool / (1 + pool / 22)
        if shortcut:
            use = supply
        v = .08 + .3 * (t / stop) ** 2
        pool += supply - use
        leaked = leak * reserve
        reserve += v * .82 * use - leaked
        tissue += (1 - v) * .82 * use
        lost += .18 * use + leaked
        total += supply
        peak = max(peak, use)
    return dict(reserve=reserve, structural=tissue, spent=lost, available=pool, supplied=total,
                peak_use=peak)


def _flux_design(rng):
    rows = [[rng.randint(32, 67) / 100, rng.randint(78, 130) / 100,
             rng.randint(7, 14), s, 7 + s] for s in range(2, 8)]
    return rows, [1.72, .22, rng.randint(18, 29), 12, 26]


def _delay(p, x, shortcut=False):
    strength, switch, lag1, lag2 = p
    early, late, mass, stop = x
    pmf = [lag1, lag2, 1 - lag1 - lag2]
    survival, readiness, moment = 1., .08, 0.
    starts, cdf, median = [0.], 0., -1
    for t in range(1, stop + 1):
        forcing = early if t <= switch else late
        readiness += .27 * (forcing - readiness)
        hazard = .013 + strength * hill(readiness, .62) * hill(mass + 2 * t, 90)
        onset = survival * (1 - exp(-hazard))
        survival -= onset
        starts.append(onset)
        complete = (onset if shortcut else fsum(w * starts[t - d] for d, w in enumerate(pmf, 1) if t >= d))
        cdf += complete
        moment += complete * (mass + 2 * t)
        if median == -1 and cdf >= .5:
            median = t
    return dict(delivered=cdf, mass_moment=moment, conditional_mass=moment / cdf,
                onset_free=survival, pending=1 - survival - cdf, median_tick=median)


def _delay_design(rng):
    rows = [[rng.randint(11, 38) / 100, rng.randint(68, 95) / 100, rng.randint(65, 85), t]
            for t in (13, 14, 15, 17, 19, 22)]
    return rows, [rng.randint(111, 142) / 100, .21, 102, 26]


_TWINS = {
    "ont_x1": _Twin(
        "ont_13", 3, _strip,
        dict(diffusion=[.14, .23, .32], relay=[0., .86, 1.21], loss=[.37, .45, .52]),
        ("left_exposure", "right_exposure", "total"),
        "Infer diffusion versus a local relay. On a nine-site strip start A, B and exposure E "
        "at zero. Copy endpoints into ghosts. Run simultaneous Euler steps of duration .25. "
        "For x=[left,right,switch,stop] add a source rate left at site 0 for the first switch "
        "steps, then right at site 8 through step stop. Diffusion contributes its coefficient "
        "times the sum of the two neighbor-minus-local differences to the rate. A diffuses "
        "with diffusion, loses fraction loss per time, and gains source + "
        "(relay * H(A,.35)) / (1 + B). B diffuses at 1.4, gains .35 times H(A,.4) and loses "
        ".24 B per time. E has rate A. Report E at sites 1,7,4 (left_exposure, right_exposure, "
        "middle_exposure), total A, A-weighted mean site centroid, total B (inhibitor) and "
        "has_relay (one if relay is positive, zero otherwise).",
        _strip_design,
    ),
    "ont_x2": _Twin(
        "ont_15", 4, _folds,
        dict(outer=[1.23, 1.53, 1.77], core=[3.38, 3.72, 4.11], distal=[1.88, 2.22, 2.64]),
        ("gap", "moment", "exposure"),
        "Reconstruct a zipper with localized stiffness using transient closure runs. On 12 sites "
        "use outer, core, distal stiffness in consecutive blocks of four. Start gaps at one, "
        "except the permanently closed seed with gap zero. x=[seed,bend,stop,limit]. Run stop "
        "simultaneous Euler steps of duration 1/16, copying endpoints into ghosts. On open "
        "sites stiffness pulls the gap toward 1.005 and each neighbor pulls it toward that "
        "neighbor's gap with coefficient .12. Also subtract from the rate the current gap "
        "times (bend plus .4 per closed neighbor). After landing, increment a site's streak "
        "if it had a closed neighbor before the step and its new gap is at most limit. "
        "Otherwise reset the streak to zero. At three consecutive successes close it forever "
        "and set its gap to zero. For exposure sum the gaps over all sites after every step "
        "including its closure updates and divide the grand total by 16. Report this exposure, "
        "final sum of gaps (gap), sum of site index times gap "
        "(moment), sum of squared gaps (residual), open_count, last_event and contact_time "
        "(maximum and sum of one-based closure steps, assigning zero to seed and unclosed).",
        _fold_design,
    ),
    "ont_x3": _Twin(
        "ont_02/07/08/24", 5, _inheritance,
        dict(write_m=[.08, .14, .20], write_p=[.35, .49, .63], gain=[.42, .57, .69],
             phase_code=list(range(8))),
        ("signal", "completed", "mass"),
        "Recover latent phase from reciprocal inheritance and account for censored mass. "
        "x=[initial maternal mark, initial paternal mark, flow, phase, slot]. A negative phase "
        "means use bit slot of phase_code (least significant bit is slot 0). Maternal bit is "
        "phase and paternal bit is its complement. Each parental mark loses 18% per cycle "
        "for five cycles, then closes fraction write_m or write_p of the remaining distance "
        "to one per cycle for four cycles. Next remove 6% per cycle and retain 92% (maternal) "
        "or 97% (paternal) of the remainder, five cycles. Report final m_mark, p_mark. Each "
        "allele has capacity .7 plus gain times its bit. Signal is the sum of capacities each "
        "weighted by .05 plus .95 H(final mark,.5). Start pool 4, mass 90, survival one. "
        "At ticks t=1..16 multiply (.55 plus .45 times signal) by (.09 plus 1.15 times the "
        "square of t/16) for conductance. Add to pool 30 divided by the sum of reciprocal "
        "conductance and reciprocal flow. Simultaneously remove 68% of the old pool and add "
        "82% of that removal to mass. Survival then decays exponentially with integrated hazard "
        ".32 times H(updated mass,130) times the square of t/16. Report signal, cumulative "
        "completed probability, and mass averaged over completion ticks weighted by survival "
        "loss, conditional on completion. Repeat with only the query bits exchanged for "
        "opposite_mass, and report contrast as original minus opposite.",
        _inheritance_design,
    ),
    "ont_x4": _Twin(
        "ont_11", 1, _founders,
        dict(permutation_rank=list(range(120)), bias=[.65, 1.1, 1.45], escape=[.07, .16, .26]),
        ("mean_a", "mean_b", "covariance"),
        "Reconstruct a hidden clone matching. x gives five tissue A counts then five tissue B "
        "counts. The permutation of 0..4 at zero-based permutation_rank in lexicographic order "
        "maps each founder index i in A to its corresponding local index in B. Founder i makes "
        "one independent binary choice shared by both tissues with odds for one equal to "
        "bias times (2+i) divided by four. Each tissue's reporter is escape plus the fraction "
        "of its total counts carrying choice one times (1-escape). Report the two population "
        "means, population covariance, probability of absolute difference above .2173 "
        "(discordant), probability both exceed .6331 (both_high), and expected B conditional "
        "on A exceeding .6331 (conditional_b).",
        _founder_design,
    ),
    "ont_x5": _Twin(
        "ont_18", 4, _branch,
        dict(base=[.11, .19, .26], wait=[.16, .23, .34], resume=[.49, .66, .82]),
        ("cycling", "delayed", "extinct"),
        "Invert a two-type branching process. Read x as three successive (intensity u, "
        "generations) pairs. Begin with one cycling tip. Each generation each cycling tip "
        "independently becomes one permanent terminal tip with probability base plus .13 u, "
        "or one delayed tip with probability wait times (1-.55 u), otherwise two cycling tips. "
        "Each already delayed tip becomes one cycling tip with probability resume minus .21 u "
        "or stays delayed. All updates are simultaneous. Report expected cycling, delayed and "
        "terminal counts, expected active count (cycling plus delayed, active_mean), and "
        "probabilities of zero, one and at least eight active tips (extinct, singleton, "
        "upper_tail) at the end.",
        _branch_design,
    ),
    "ont_x6": _Twin(
        "ont_09/10", 3, _contacts,
        dict(stride=[1, 2, 3], delay=[1, 3, 5], feedback=[.21, .32, .47]),
        ("committed", "weighted", "uncommitted"),
        "Identify a delayed contact graph on seven indexed sites arranged in a ring. x gives "
        "[strength,switch,center,stop]. Initialize signals to .1, free pools to one and both "
        "commitment pools to zero. For the first switch steps expose center, then its index "
        "plus one modulo seven through step stop. Update simultaneously using old states. "
        "For signal z the gain rate is .9 times (.18 plus strength if exposed, otherwise .18) "
        "times (1-z). The loss rate is z times (.3 plus feedback times the sum of signals at "
        "sites stride indices on either side modulo seven from delay steps before the current "
        "old state, clamped to initialization). Advance signal by one quarter of net rate. "
        "During that step route fractions .22 H(z,.45) and .12 times (1-z) of old free pool "
        "into permanent primary and secondary commitments, respectively. Report total primary "
        "(committed), total secondary (other), total free (uncommitted), sum of primary times "
        "(site index plus one) as weighted, center_free at the original center, and final "
        "neighbor_signal at center plus one modulo seven.",
        _contact_design,
    ),
    "ont_x7": _Twin(
        "ont_19/21", 5, _flux,
        dict(conductance=[.29, .5, .79], leak=[.03, .08, .14], utilization=[.45, .67, .87]),
        ("reserve", "structural", "spent"),
        "Recover the identifiable conductance (area times permeability divided by thickness) "
        "of a synthetic transfer model. Explain why the individual factors are ambiguous. "
        "x=[q1,q2,delta,switch,stop]. Initialize available, structural, reserve, spent and "
        "supplied to 4,84,6,0,0. For steps t=0 through stop minus one, use flows q1,q2 for "
        "the first switch steps, then q2,q1. Input equals delta divided by the sum of the "
        "reciprocals of conductance, first flow and .7 times second flow. Add input to supplied "
        "and available. Simultaneously withdraw utilization times OLD available divided by "
        "(1 plus old available/22). Allocate 18% of withdrawal to spent, and split the remainder "
        "between reserve and structural with reserve fraction .08 plus .3 times the square "
        "of t/stop. Also move fraction leak of old reserve to spent. Report all final states "
        "and the largest single withdrawal (peak_use).",
        _flux_design,
    ),
    "ont_x8": _Twin(
        "ont_23", 5, _delay,
        dict(strength=[.17, .26, .37], switch=[4, 7, 10], lag1=[.15, .31, .45], lag2=[.2, .36, .49]),
        ("delivered", "mass_moment"),
        "Deconvolve onset and right-censored completion. x=[early,late,initial mass,stop]. "
        "Start readiness .08 and onset-free probability one. At ticks t=1 through stop, move "
        "readiness 27% of the distance to early for the first switch ticks and to late after "
        "that. Mass increases by two each tick. Decay onset-free probability exponentially "
        "with integrated hazard .013 plus strength times H(updated readiness,.62) times "
        "H(updated mass,90). The lost probability starts a delay of one, two or three ticks "
        "with probabilities lag1, lag2 and the remainder. Report cumulative completed "
        "probability as delivered, final onset_free, started but still pending, and earliest "
        "tick cumulative completion reaches .5 or -1 if absent (median_tick). Report "
        "mass_moment, the sum of completion-tick mass weighted by that tick's completion "
        "probability increment, and conditional_mass among completions by stop.",
        _delay_design,
    ),
}


def _measure(twin, inputs, true, retention, rng):
    rows = []
    detector = dict.fromkeys(twin.channels, 0.)
    for x in inputs:
        state = twin.model(true, x)
        y = {}
        for k in detector:
            detector[k] += (1 - retention) * (state[k] - detector[k])
            y[k] = round(detector[k] + rng.uniform(-.99, .99) * _ERROR, 9)
        rows.append({"x": x, "y": y})
    return rows


def _deconvolve(data, retention):
    """An outer bound on each raw measurement accounting for both noisy terms."""
    rows, last = [], {}
    for row in data["rows"]:
        current = row["y"]
        rows.append({k: (v - retention * last.get(k, 0)) / (1 - retention) for k, v in current.items()})
        last = current
    return rows, data["max_error"] * (1 + retention) / (1 - retention)


def _solutions(twin, data):
    panels = {h: _deconvolve(data, h) for h in data["retention_levels"]}
    levels = [data["levels"][k] for k in twin.levels]
    for p in product(*levels):
        plausible = list(panels)
        for j, row in enumerate(data["rows"]):
            if twin.model is _founders:
                out = _founders(p, row["x"], moments_only=True)
            else:
                out = twin.model(p, row["x"])
            plausible = [
                h for h in plausible
                if all(abs(out[k] - panels[h][0][j][k]) <= panels[h][1] for k in twin.channels)
            ]
            if not plausible:
                break
        for h in plausible:
            yield p, h


def _forecast(twin, p, retention, query, shortcut=False):
    return {
        "retention": retention, **dict(zip(twin.levels, p, strict=True)),
        **twin.model(p, query, shortcut),
    }


def recover(task_id, data):
    """Recover one query using only public observations, independently of seed and gold."""
    twin = _TWINS[task_id]
    [(params, retention)] = _solutions(twin, data)
    return _forecast(twin, params, retention, data["query"])


def _case(task_id, seed):
    rng = Random(f"ontogeny:{task_id}:{seed}")
    twin = _TWINS[task_id]
    p = tuple(rng.choice(grid) for grid in twin.levels.values())
    retention = rng.choice(_MEMORY)
    rows, query = twin.design(rng)
    panel = {
        "levels": {name: list(grid) for name, grid in twin.levels.items()}, "retention_levels": list(_MEMORY), "max_error": _ERROR,
        "rows": _measure(twin, rows, p, retention, rng), "query": query,
    }
    values = _forecast(twin, p, retention, query)
    # Even give generic regressors the true detector coefficient so they
    # compare the same raw quantities as the query, up to measurement error.
    raw, _ = _deconvolve(panel, retention)
    return Case(
        id=task_id, layer=_LAYERS[twin.layer],
        prompt=(
            "Synthetic inverse model in arbitrary units, zero-based indices. H(v,k) denotes "
            "the square of v divided by the sum of the squares of v and k. Each calibration "
            "row resets the dynamics at x. Each channel of y records a detector with memory "
            "across rows in listed order. Starting at zero, retain fraction retention of "
            "that detector's previous noiseless reading and fill the complementary fraction "
            "with the current raw output. Only then add noise bounded by max_error, with "
            "no feedback from noise. Recover the unique common retention from retention_levels "
            "and one value per parameter from levels. Report all these fitted parameters by "
            "name and the query's raw outputs without detector memory or noise. " + twin.prompt
        ),
        observations=panel, values=values,
        tolerances={k: 0. if isinstance(v, int) else 1e-6 for k, v in values.items()},
        recovered=recover(task_id, panel), shortcut=_forecast(twin, p, retention, query, True),
        train=list(zip(rows, raw, strict=True)), query=query,
        sources=[f"Synthetic inverse twin of OntogenyBench {twin.source}."],
    )


def cases(seed: int) -> list[Case]:
    return [_case(task_id, seed) for task_id in _TWINS]
