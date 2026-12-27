# What size decrease is unavoidable?

After the main analysis. For overlap m and each rank j, minimize the jth largest observed drop Y minus Z over all pairings without baseline constraints. First discard j−1 pairs, then minimize the largest decrease among m−j+1 pairs. Choose the smallest earlier and largest later readings and pair in sorted order. Any crossing can be uncrossed without increasing the maximum. Extend with arbitrary unused pairs. These are sharp componentwise bounds, and the minimizing matches can differ across ranks.

Check every bound independently via maximum matching at the threshold, and verify the count bounds against the integer program. Account for ±2 pixels by subtracting four pixels from the extremal decrease. Repeat for 7 through 10 overlaps. Report the largest common per-marker error radius that would still guarantee three strict decreases at overlap nine.

Numerical measurement uncertainty is distinct from plotting uncertainty. Compare with the absolute differences in the published flow-FISH duplicates from Gutiérrez-Rodrigues et al., Table S2. These are a scale reference. Do not assume independent studies, the same lab conditions, the same patient population or independence of errors. No correction of the trial measurements from those pairs.
