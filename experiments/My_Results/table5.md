# Table 5


<table>
<thead>
<tr><th rowspan="2">Model</th><th rowspan="2">Dataset</th><th colspan="2">ARROWCLOAK</th><th colspan="2">Prior Best</th></tr>
<tr><th>Msur</th><th>Rel.Black</th><th>Msur</th><th>Rel.Black</th></tr>
</thead>
<tbody>
<tr><th rowspan="3">ViT-Base</th><td>C10</td><td>60.71%</td><td>1.17×</td><td>96.75%</td><td>1.86×</td></tr>
<tr><td>C100</td><td>53.57%</td><td>1.22×</td><td>85.89%</td><td>1.95×</td></tr>
<tr><td>F101</td><td>37.78%</td><td>1.12×</td><td>82.82%</td><td>2.46×</td></tr>
<tr><th rowspan="4">BERT-Base</th><td>MNLI</td><td>57.04%</td><td>1.01×</td><td>82.79%</td><td>1.47×</td></tr>
<tr><td>QQP</td><td>74.01%</td><td>0.98×</td><td>87.01%</td><td>1.15×</td></tr>
<tr><td>SST-2</td><td>73.51%</td><td>1.33×</td><td>90.37%</td><td>1.63×</td></tr>
<tr><td>QNLI</td><td>63.45%</td><td>0.90×</td><td>90.90%</td><td>1.29×</td></tr>
<tr><th rowspan="4">GPT2-Base</th><td>MNLI</td><td>48.54%</td><td>1.14×</td><td>72.12%</td><td>1.69×</td></tr>
<tr><td>QQP</td><td>73.98%</td><td>1.04×</td><td>85.87%</td><td>1.21×</td></tr>
<tr><td>SST-2</td><td>52.52%</td><td>1.08×</td><td>89.45%</td><td>1.83×</td></tr>
<tr><td>QNLI</td><td>52.33%</td><td>1.12×</td><td>85.06%</td><td>1.82×</td></tr>
<tr><th rowspan="1">GPT2-XL</th><td>SST-2</td><td>61.35%</td><td>0.91×</td><td>94.38%</td><td>1.39×</td></tr>
<tr><th colspan="2">Average</th><td>59.07%</td><td>1.08×</td><td>86.95%</td><td>1.65×</td></tr>
</tbody>
</table>

已填入 12/12 个本地 Black-box 分母。
逐行选择的 Prior Best 方法和各项原始来源见 `table5.csv`。
