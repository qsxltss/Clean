# Table 3

<table>
<thead>
<tr><th rowspan="2">Model</th><th rowspan="2">Dataset</th><th colspan="2">SOTER</th><th colspan="2">TSQP</th><th colspan="2">TransLinkGuard</th><th colspan="2">Tempo</th><th colspan="2">ShadowNet</th><th rowspan="2">White-box</th><th rowspan="2">Black-box</th></tr>
<tr><th>M<sub>obf</sub>-Based</th><th>Our Attack</th><th>M<sub>obf</sub>-Based</th><th>Our Attack</th><th>M<sub>obf</sub>-Based</th><th>Our Attack</th><th>M<sub>obf</sub>-Based</th><th>Our Attack</th><th>M<sub>obf</sub>-Based</th><th>Our Attack</th></tr>
</thead>
<tbody>
<tr><th rowspan="3">ViT-Base</th><td>C10</td><td>9.21%</td><td>96.75%</td><td>11.04%</td><td>97.30%</td><td>12.81%</td><td>97.81%</td><td>16.36%</td><td>97.77%</td><td>9.39%</td><td>97.89%</td><td>98.98%</td><td>51.92%</td></tr>
<tr><td>C100</td><td>1.28%</td><td>86.78%</td><td>2.27%</td><td>85.89%</td><td>2.35%</td><td>88.68%</td><td>2.43%</td><td>89.22%</td><td>1.57%</td><td>89.22%</td><td>92.59%</td><td>44.08%</td></tr>
<tr><td>F101</td><td>1.14%</td><td>83.05%</td><td>0.98%</td><td>82.82%</td><td>1.33%</td><td>84.74%</td><td>1.45%</td><td>84.13%</td><td>0.95%</td><td>83.64%</td><td>91.63%</td><td>33.67%</td></tr>
<tr><th rowspan="4">BERT-Base</th><td>MNLI</td><td>32.90%</td><td>83.16%</td><td>33.51%</td><td>82.79%</td><td>32.74%</td><td>83.49%</td><td>33.26%</td><td>83.48%</td><td>31.95%</td><td>83.43%</td><td>83.91%</td><td>56.48%</td></tr>
<tr><td>QQP</td><td>46.12%</td><td>89.92%</td><td>37.67%</td><td>87.01%</td><td>67.71%</td><td>90.49%</td><td>36.81%</td><td>90.53%</td><td>63.18%</td><td>90.52%</td><td>90.80%</td><td>75.36%</td></tr>
<tr><td>SST-2</td><td>51.61%</td><td>90.37%</td><td>51.15%</td><td>90.71%</td><td>50.92%</td><td>91.28%</td><td>49.20%</td><td>91.28%</td><td>50.92%</td><td>91.40%</td><td>91.86%</td><td>55.28%</td></tr>
<tr><td>QNLI</td><td>49.31%</td><td>91.03%</td><td>49.59%</td><td>90.90%</td><td>49.46%</td><td>91.01%</td><td>49.46%</td><td>91.01%</td><td>50.54%</td><td>90.92%</td><td>90.61%</td><td>70.60%</td></tr>
<tr><th rowspan="4">GPT2-Base</th><td>MNLI</td><td>32.79%</td><td>79.87%</td><td>32.74%</td><td>72.12%</td><td>34.14%</td><td>81.03%</td><td>32.71%</td><td>81.02%</td><td>33.39%</td><td>81.05%</td><td>81.15%</td><td>42.64%</td></tr>
<tr><td>QQP</td><td>55.06%</td><td>85.87%</td><td>62.67%</td><td>86.28%</td><td>63.60%</td><td>86.82%</td><td>59.85%</td><td>86.80%</td><td>61.95%</td><td>86.80%</td><td>87.27%</td><td>70.89%</td></tr>
<tr><td>SST-2</td><td>48.74%</td><td>89.45%</td><td>48.39%</td><td>90.02%</td><td>50.92%</td><td>89.91%</td><td>50.00%</td><td>90.02%</td><td>49.43%</td><td>89.91%</td><td>91.28%</td><td>48.85%</td></tr>
<tr><td>QNLI</td><td>49.22%</td><td>85.06%</td><td>49.44%</td><td>85.76%</td><td>52.15%</td><td>85.69%</td><td>48.65%</td><td>85.65%</td><td>51.16%</td><td>85.65%</td><td>86.69%</td><td>46.66%</td></tr>
<tr><th rowspan="1">GPT2-XL</th><td>SST-2</td><td>48.05%</td><td>94.72%</td><td>50.92%</td><td>94.38%</td><td>51.26%</td><td>94.38%</td><td>51.49%</td><td>94.38%</td><td>50.46%</td><td>94.38%</td><td>94.38%</td><td>67.78%</td></tr>
<tr><th colspan="2">Average</th><td>0.61×</td><td>1.67×</td><td>0.62×</td><td>1.65×</td><td>0.67×</td><td>1.69×</td><td>0.63×</td><td>1.69×</td><td>0.65×</td><td>1.68×</td><td>1.72×</td><td>1.00×</td></tr>
</tbody>
</table>

已填入 144/144 个数值。
原始数值及逐格来源见 `table3.csv`、`sources.csv`。
