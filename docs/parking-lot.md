# Parking lot

Ideas that are out of scope for the current work. One bullet per idea: the idea, the date, where it
came from, and a pointer to a detail doc when there is one.

- **An established show's feed dropping to 0 episodes is silent.** The planner reads an empty feed
  as "nothing to do", so a feed outage (Observing Japan's feed returned 0, then 7 minutes later, on
  2026-09-02, and 0 again in the 2026-12-14 nightly) looks the same as a quiet night. A show that
  held N > 0 episodes and now lists 0 should fail loudly. 2026-12-14, from closing `viamodal-5zq`
  when that show was dropped from the nightly (fe54073).
