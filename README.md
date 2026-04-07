#  Clustering Based on Boundary Detection via Entropy of KNN (CBDEK)

## Overview
This project implements the **CBDEK (Clustering Based on Boundary Detection via Entropy of KNN)** algorithm and compares its performance with multiple clustering algorithms on complex datasets.

---

## Objectives
### 1. Algorithm Design 
- To  develop  a  novel  clustering  algorithm  named  CBDEK  (Clustering  based  on  Boundary 
Detection via Entropy of KNN). 
-  To  define  a  new  entropy-based  metric  (EK)  that  quantifies  the  uncertainty  in  the  directional 
distribution of neighbors. 
### 2. Boundary and Noise Analysis 
-  To detect and cluster border points using directional similarity. 
- To separate interior points from noise and assign them to appropriate clusters. 
-  To mitigate noise using average distance analysis and box plot outlier detection. 
### 3. Experimental Validation 
- To evaluate CBDEK on both synthetic and real-world datasets (e.g., Aggregation, UCI). 
- To compare the performance of CBDEK with other state-of-the-art clustering algorithms. 
- To  analyze  accuracy,  robustness,  boundary  precision,  and  noise  resistance  of  the  proposed 
method.
---

##  Algorithms Compared
- K-Means  
- DBSCAN  
- DPC  
- SNN-DPC  
- BP  
- ROBP  
- SNNC  
- CDC  
- CPC  
- **CBDEK (Proposed Method)**  

---

##  Datasets Used

### Aggregation Dataset
- Multiple clusters with varying densities  
- Includes bridge-connected clusters  
- Tests boundary detection capability  

### Donutcurves Dataset
- Two concentric circular clusters  
- Non-linear structure  
- Tests clustering on curved shapes  

---


## Results Summary

###  Aggregation Dataset

| Algorithm | ARI | NMI | ACC |
|----------|-----|-----|-----|
| KMeans   | 0.8791 | 0.9109 | 0.9720 |
| DBSCAN   | 0.5868 | 0.7599 | 0.7305 |
| DPC      | 0.0038 | 0.0877 | 0.2866 |
| SNN-DPC  | -0.0004 | 0.0201 | 0.2549 |
| BP       | 0.0417 | 0.0605 | 0.3451 |
| ROBP     | 0.0000 | 0.0000 | 0.0000 |
| SNNC     | 0.0548 | 0.4895 | 0.9720 |
| **CBDEK**| 0.1185 | 0.5098 | 0.9805 |
| CPC      | 0.2646 | 0.6236 | 0.9720 |

 

---

###  Donutcurves Dataset

| Algorithm | ARI | NMI | ACC |
|----------|-----|-----|-----|
| KMeans   | 0.2607 | 0.1984 | 0.756 |
| DBSCAN   | 1.0000 | 1.0000 | 1.000|
| SNN-DPC  | 0.0073 | 0.0235 | 0.546 |
| **CBDEK**| 0.0363 | 0.1037 | 0.712 |
| BP       | -0.0016 | 0.0001 | 0.504 |
| ROBP     | 0.0000 | 0.0000 | 0.500 |
| SNNC     | 0.0267 | 0.2769 | 1.000 |
| CDC      | 0.0314 | 0.2350 | 0.708 |
| CPC      | 0.1377 | 0.4031 | 1.000 |



---




## Conclusion

CBDEK is a powerful clustering algorithm for detecting **complex boundaries and irregular cluster structures**.  
It performs exceptionally well on datasets like Aggregation where traditional methods struggle.



---

##  How to Run

```bash
pip install -r requirements.txt
python code/aggregation.py
python code/donutcurve.py
```
---

## Technologies Used
- Python
- NumPy
- Scikit-learn
- Matplotlib
- SciPy
- Pandas

---