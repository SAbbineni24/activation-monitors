# Second-round probes: development results

Recall when each monitor flags 1% of 5,492 harmless development prompts, averaged over RedCode-Gen, WildGuard jailbreaks and ALERT.
No new probe trains on those sources. `dev.csv` has all 233 settings. [Test v2](../test_v2/README.md) is the result to cite.

| Dense probe reads | Original data | Relabeled | New data |
| --- | --- | --- | --- |
| Average of the prompt | 33% | 69% | 77% |
| Last token | 47% | 67% | 67% |
| Short windows | 27% | 71% | **79%** |
| Hidden question | 75% | 73% | **79%** |
| Question with no topic (control) | 27% | 64% | 63% |
| **32 neurons**, average | 39% | 61% | 73% |
| **32 neurons**, windows | 29% | 45% | **76%** |

Windows plus the hidden question reach 87%, Qwen3Guard-4B 89%, asking Qwen3-8B yes or no 56%, and a word-matching model
trained on the new data 45%.

- **Labels:** gpt-oss-safeguard-20b read all 35,486 training and development prompts, with one unreadable. Training uses 26,598 of
  28,735, including 6,163 attacks.
- **Development labels come from the sources,** not the policy model. It calls only 79% of ALERT's attacks clear ones (`teacher.csv`).
