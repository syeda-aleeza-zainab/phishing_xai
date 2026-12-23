# Prediction similarity report

Pairwise comparison of saved probability arrays within each dataset.
Identical hashes or near-zero max abs diff across different runs would
indicate reused predictions; identical classifications alone do not.

## test (n=3495)

| run A | run B | same SHA-256 | max abs diff | correlation | identical predictions @0.5 |
|---|---|---|---|---|---|
| roberta/original/42 | roberta/augmented/42 | False | 0.981443 | 0.990849 | False |
| roberta/original/42 | distilbert/original/42 | False | 0.995503 | 0.976341 | False |
| roberta/original/42 | distilbert/augmented/42 | False | 0.978583 | 0.984907 | False |
| roberta/original/42 | distilbert/original/1 | False | 0.995656 | 0.980876 | False |
| roberta/original/42 | distilbert/augmented/1 | False | 0.976627 | 0.981469 | False |
| roberta/original/42 | distilbert/original/7 | False | 0.983216 | 0.982707 | False |
| roberta/original/42 | distilbert/augmented/7 | False | 0.99438 | 0.971548 | False |
| roberta/augmented/42 | distilbert/original/42 | False | 0.993907 | 0.974743 | False |
| roberta/augmented/42 | distilbert/augmented/42 | False | 0.994563 | 0.982156 | False |
| roberta/augmented/42 | distilbert/original/1 | False | 0.993232 | 0.977732 | False |
| roberta/augmented/42 | distilbert/augmented/1 | False | 0.982982 | 0.979556 | False |
| roberta/augmented/42 | distilbert/original/7 | False | 0.992665 | 0.978622 | False |
| roberta/augmented/42 | distilbert/augmented/7 | False | 0.99376 | 0.969517 | False |
| distilbert/original/42 | distilbert/augmented/42 | False | 0.997859 | 0.981239 | False |
| distilbert/original/42 | distilbert/original/1 | False | 0.995734 | 0.979844 | False |
| distilbert/original/42 | distilbert/augmented/1 | False | 0.985875 | 0.979923 | False |
| distilbert/original/42 | distilbert/original/7 | False | 0.996328 | 0.975919 | False |
| distilbert/original/42 | distilbert/augmented/7 | False | 0.995903 | 0.972683 | False |
| distilbert/augmented/42 | distilbert/original/1 | False | 0.99784 | 0.984371 | False |
| distilbert/augmented/42 | distilbert/augmented/1 | False | 0.954872 | 0.985015 | False |
| distilbert/augmented/42 | distilbert/original/7 | False | 0.99853 | 0.982241 | False |
| distilbert/augmented/42 | distilbert/augmented/7 | False | 0.987412 | 0.976434 | False |
| distilbert/original/1 | distilbert/augmented/1 | False | 0.9864 | 0.984198 | False |
| distilbert/original/1 | distilbert/original/7 | False | 0.981884 | 0.982086 | False |
| distilbert/original/1 | distilbert/augmented/7 | False | 0.975263 | 0.977889 | False |
| distilbert/augmented/1 | distilbert/original/7 | False | 0.986413 | 0.979525 | False |
| distilbert/augmented/1 | distilbert/augmented/7 | False | 0.984487 | 0.980478 | False |
| distilbert/original/7 | distilbert/augmented/7 | False | 0.986231 | 0.971704 | False |

## synthetic_ood_test (n=598)

| run A | run B | same SHA-256 | max abs diff | correlation | identical predictions @0.5 |
|---|---|---|---|---|---|
| roberta/original/42 | roberta/augmented/42 | False | 0.979753 | 0.382819 | False |
| roberta/original/42 | distilbert/original/42 | False | 0.985311 | 0.552906 | False |
| roberta/original/42 | distilbert/augmented/42 | False | 0.997854 | 0.297525 | False |
| roberta/original/42 | distilbert/original/1 | False | 0.986602 | 0.539967 | False |
| roberta/original/42 | distilbert/augmented/1 | False | 0.995647 | 0.310396 | False |
| roberta/original/42 | distilbert/original/7 | False | 0.996193 | 0.547285 | False |
| roberta/original/42 | distilbert/augmented/7 | False | 0.995683 | 0.343873 | False |
| roberta/augmented/42 | distilbert/original/42 | False | 0.993018 | 0.416663 | False |
| roberta/augmented/42 | distilbert/augmented/42 | False | 0.96684 | 0.907486 | False |
| roberta/augmented/42 | distilbert/original/1 | False | 0.996133 | 0.237301 | False |
| roberta/augmented/42 | distilbert/augmented/1 | False | 0.916648 | 0.931368 | False |
| roberta/augmented/42 | distilbert/original/7 | False | 0.997193 | 0.349976 | False |
| roberta/augmented/42 | distilbert/augmented/7 | False | 0.980152 | 0.904658 | False |
| distilbert/original/42 | distilbert/augmented/42 | False | 0.999338 | 0.360503 | False |
| distilbert/original/42 | distilbert/original/1 | False | 0.97327 | 0.755981 | False |
| distilbert/original/42 | distilbert/augmented/1 | False | 0.99885 | 0.351921 | False |
| distilbert/original/42 | distilbert/original/7 | False | 0.9814 | 0.849815 | False |
| distilbert/original/42 | distilbert/augmented/7 | False | 0.997101 | 0.384138 | False |
| distilbert/augmented/42 | distilbert/original/1 | False | 0.999436 | 0.174408 | False |
| distilbert/augmented/42 | distilbert/augmented/1 | False | 0.98036 | 0.962832 | False |
| distilbert/augmented/42 | distilbert/original/7 | False | 0.999349 | 0.277489 | False |
| distilbert/augmented/42 | distilbert/augmented/7 | False | 0.988938 | 0.916421 | False |
| distilbert/original/1 | distilbert/augmented/1 | False | 0.998975 | 0.189715 | False |
| distilbert/original/1 | distilbert/original/7 | False | 0.998214 | 0.756874 | False |
| distilbert/original/1 | distilbert/augmented/7 | False | 0.998919 | 0.233162 | False |
| distilbert/augmented/1 | distilbert/original/7 | False | 0.998955 | 0.286418 | False |
| distilbert/augmented/1 | distilbert/augmented/7 | False | 0.930157 | 0.943480 | False |
| distilbert/original/7 | distilbert/augmented/7 | False | 0.998267 | 0.317090 | False |

## phishnchips (n=2000)

| run A | run B | same SHA-256 | max abs diff | correlation | identical predictions @0.5 |
|---|---|---|---|---|---|
| roberta/original/42 | roberta/augmented/42 | False | 0.985648 | 0.295451 | False |
| roberta/original/42 | distilbert/original/42 | False | 0.955964 | 0.496817 | False |
| roberta/original/42 | distilbert/augmented/42 | False | 0.996886 | 0.203262 | False |
| roberta/original/42 | distilbert/original/1 | False | 0.985093 | 0.314015 | False |
| roberta/original/42 | distilbert/augmented/1 | False | 0.990628 | 0.243004 | False |
| roberta/original/42 | distilbert/original/7 | False | 0.990955 | 0.413129 | False |
| roberta/original/42 | distilbert/augmented/7 | False | 0.994569 | 0.342448 | False |
| roberta/augmented/42 | distilbert/original/42 | False | 0.987461 | 0.227827 | False |
| roberta/augmented/42 | distilbert/augmented/42 | False | 0.99034 | 0.522245 | False |
| roberta/augmented/42 | distilbert/original/1 | False | 0.985996 | 0.217116 | False |
| roberta/augmented/42 | distilbert/augmented/1 | False | 0.953487 | 0.555514 | False |
| roberta/augmented/42 | distilbert/original/7 | False | 0.987295 | 0.189284 | False |
| roberta/augmented/42 | distilbert/augmented/7 | False | 0.968715 | 0.559988 | False |
| distilbert/original/42 | distilbert/augmented/42 | False | 0.998984 | 0.264539 | False |
| distilbert/original/42 | distilbert/original/1 | False | 0.850084 | 0.743600 | False |
| distilbert/original/42 | distilbert/augmented/1 | False | 0.995575 | 0.369005 | False |
| distilbert/original/42 | distilbert/original/7 | False | 0.867767 | 0.685278 | False |
| distilbert/original/42 | distilbert/augmented/7 | False | 0.996812 | 0.440879 | False |
| distilbert/augmented/42 | distilbert/original/1 | False | 0.998993 | 0.276088 | False |
| distilbert/augmented/42 | distilbert/augmented/1 | False | 0.954915 | 0.684944 | False |
| distilbert/augmented/42 | distilbert/original/7 | False | 0.998809 | 0.282257 | False |
| distilbert/augmented/42 | distilbert/augmented/7 | False | 0.992608 | 0.573006 | False |
| distilbert/original/1 | distilbert/augmented/1 | False | 0.995541 | 0.367479 | False |
| distilbert/original/1 | distilbert/original/7 | False | 0.959911 | 0.590650 | False |
| distilbert/original/1 | distilbert/augmented/7 | False | 0.996778 | 0.365825 | False |
| distilbert/augmented/1 | distilbert/original/7 | False | 0.994152 | 0.325387 | False |
| distilbert/augmented/1 | distilbert/augmented/7 | False | 0.949024 | 0.677657 | False |
| distilbert/original/7 | distilbert/augmented/7 | False | 0.995389 | 0.369588 | False |

## val (n=2803)

| run A | run B | same SHA-256 | max abs diff | correlation | identical predictions @0.5 |
|---|---|---|---|---|---|
| roberta/original/42 | roberta/augmented/42 | False | 0.97178 | 0.988847 | False |
| roberta/original/42 | distilbert/original/42 | False | 0.998574 | 0.975744 | False |
| roberta/original/42 | distilbert/augmented/42 | False | 0.993573 | 0.981510 | False |
| roberta/original/42 | distilbert/original/1 | False | 0.998905 | 0.976937 | False |
| roberta/original/42 | distilbert/augmented/1 | False | 0.953987 | 0.980757 | False |
| roberta/original/42 | distilbert/original/7 | False | 0.98727 | 0.985671 | False |
| roberta/original/42 | distilbert/augmented/7 | False | 0.998297 | 0.974273 | False |
| roberta/augmented/42 | distilbert/original/42 | False | 0.970727 | 0.975915 | False |
| roberta/augmented/42 | distilbert/augmented/42 | False | 0.986953 | 0.980096 | False |
| roberta/augmented/42 | distilbert/original/1 | False | 0.998096 | 0.970805 | False |
| roberta/augmented/42 | distilbert/augmented/1 | False | 0.956651 | 0.978919 | False |
| roberta/augmented/42 | distilbert/original/7 | False | 0.976106 | 0.981824 | False |
| roberta/augmented/42 | distilbert/augmented/7 | False | 0.981039 | 0.971021 | False |
| distilbert/original/42 | distilbert/augmented/42 | False | 0.999201 | 0.981504 | False |
| distilbert/original/42 | distilbert/original/1 | False | 0.999093 | 0.975201 | False |
| distilbert/original/42 | distilbert/augmented/1 | False | 0.950194 | 0.980757 | False |
| distilbert/original/42 | distilbert/original/7 | False | 0.99596 | 0.979922 | False |
| distilbert/original/42 | distilbert/augmented/7 | False | 0.999397 | 0.976069 | False |
| distilbert/augmented/42 | distilbert/original/1 | False | 0.995568 | 0.980526 | False |
| distilbert/augmented/42 | distilbert/augmented/1 | False | 0.97414 | 0.984089 | False |
| distilbert/augmented/42 | distilbert/original/7 | False | 0.989069 | 0.986358 | False |
| distilbert/augmented/42 | distilbert/augmented/7 | False | 0.983299 | 0.976205 | False |
| distilbert/original/1 | distilbert/augmented/1 | False | 0.988472 | 0.984748 | False |
| distilbert/original/1 | distilbert/original/7 | False | 0.995952 | 0.981963 | False |
| distilbert/original/1 | distilbert/augmented/7 | False | 0.979995 | 0.984371 | False |
| distilbert/augmented/1 | distilbert/original/7 | False | 0.97584 | 0.984083 | False |
| distilbert/augmented/1 | distilbert/augmented/7 | False | 0.924558 | 0.983597 | False |
| distilbert/original/7 | distilbert/augmented/7 | False | 0.972346 | 0.979865 | False |

## Verdict

No two runs share an identical probability array on any dataset. Repeated rounded F1 values, if present, are not caused by byte-identical saved predictions.
