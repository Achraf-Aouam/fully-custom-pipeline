================================================================================
CORRELATION ANALYSIS REPORT
================================================================================

Total features analyzed: 36
Features with |r| >= 0.15: 35

TOP 15 FEATURES BY POINT-BISERIAL CORRELATION:
--------------------------------------------------------------------------------
Rank   Feature                                  Correlation     P-value      Significant
--------------------------------------------------------------------------------
17     values_min                               +0.5779        3.2229e-05   ***
3      min_logprob                              +0.5644        5.3836e-05   ***
18     values_count                             -0.5500        9.0979e-05   ***
6      num_tokens                               -0.5473        9.9953e-05   ***
29     max_drop_1step                           -0.5387        1.3456e-04   ***
10     num_low_conf_tokens                      -0.5149        2.9616e-04   ***
35     num_alternatives_considered              -0.4975        5.0758e-04   ***
28     perplexity_last_10                       -0.4770        9.2454e-04   ***
34     min_delta_top2_alt                       +0.4354        2.7948e-03   **
8      min_delta_top2                           +0.4354        2.7948e-03   **
36     entropy_estimate                         -0.3971        6.9122e-03   **
14     structural_count                         -0.3950        7.2409e-03   **
1      mean_logprob                             +0.3662        1.3358e-02   *
2      geo_mean_logprob                         +0.3662        1.3358e-02   *
22     whitespace_count                         -0.3640        1.3960e-02   *


TOP 15 FEATURES BY MUTUAL INFORMATION:
--------------------------------------------------------------------------------
Rank   Feature                                  MI Score    
--------------------------------------------------------------------------------
6      num_tokens                                 0.3668
22     values_count                               0.3563
29     perplexity_normalized                      0.3481
10     num_low_conf_tokens                        0.3246
2      geo_mean_logprob                           0.2525
1      mean_logprob                               0.2525
28     perplexity_full                            0.2505
21     values_min                                 0.2376
39     num_alternatives_considered                0.2356
3      min_logprob                                0.2308
34     num_drops_gt_1                             0.2224
36     position_of_worst_token                    0.2150
19     values_mean_logprob                        0.2008
20     values_geo_mean                            0.2008
30     perplexity_values_only                     0.1950


FEATURES WITH |r| >= 0.15 (RECOMMENDED FOR MODELING):
--------------------------------------------------------------------------------
  • values_min                               (r = +0.5779, p = 3.2229e-05)
  • min_logprob                              (r = +0.5644, p = 5.3836e-05)
  • values_count                             (r = -0.5500, p = 9.0979e-05)
  • num_tokens                               (r = -0.5473, p = 9.9953e-05)
  • max_drop_1step                           (r = -0.5387, p = 1.3456e-04)
  • num_low_conf_tokens                      (r = -0.5149, p = 2.9616e-04)
  • num_alternatives_considered              (r = -0.4975, p = 5.0758e-04)
  • perplexity_last_10                       (r = -0.4770, p = 9.2454e-04)
  • min_delta_top2_alt                       (r = +0.4354, p = 2.7948e-03)
  • min_delta_top2                           (r = +0.4354, p = 2.7948e-03)
  • entropy_estimate                         (r = -0.3971, p = 6.9122e-03)
  • structural_count                         (r = -0.3950, p = 7.2409e-03)
  • mean_logprob                             (r = +0.3662, p = 1.3358e-02)
  • geo_mean_logprob                         (r = +0.3662, p = 1.3358e-02)
  • whitespace_count                         (r = -0.3640, p = 1.3960e-02)
  • values_mean_logprob                      (r = +0.3571, p = 1.6049e-02)
  • values_geo_mean                          (r = +0.3571, p = 1.6049e-02)
  • logprob_variance                         (r = -0.3542, p = 1.6989e-02)
  • num_drops_gt_1                           (r = -0.3501, p = 1.8394e-02)
  • p10_logprob                              (r = +0.3412, p = 2.1793e-02)
  • longest_low_confidence_streak            (r = -0.3346, p = 2.4662e-02)
  • perplexity_full                          (r = -0.3254, p = 2.9155e-02)
  • perplexity_values_only                   (r = -0.3102, p = 3.8102e-02)
  • position_of_worst_token                  (r = -0.2984, p = 4.6469e-02)
  • perplexity_first_10                      (r = -0.2937, p = 5.0237e-02)
  • perplexity_normalized                    (r = +0.2756, p = 6.6863e-02)
  • mean_delta_top2                          (r = +0.2164, p = 1.5340e-01)
  • mean_delta_top2_alt                      (r = +0.2164, p = 1.5340e-01)
  • structural_min                           (r = +0.2079, p = 1.7056e-01)
  • structural_mean_logprob                  (r = +0.2070, p = 1.7254e-01)
  • structural_geo_mean                      (r = +0.2070, p = 1.7254e-01)
  • whitespace_min                           (r = +0.2045, p = 1.7782e-01)
  • whitespace_mean_logprob                  (r = +0.1949, p = 1.9960e-01)
  • whitespace_geo_mean                      (r = +0.1949, p = 1.9960e-01)
  • ratio_value_to_structural                (r = +0.1822, p = 2.3104e-01)


KEY INSIGHTS:
--------------------------------------------------------------------------------
  • Best single predictor: values_min (r = +0.5779)
  • Structural signals passing threshold: 12
  • Perplexity signals passing threshold: 5
  • Delta signals passing threshold: 4
  • Content-segmented signals passing threshold: 9

================================================================================