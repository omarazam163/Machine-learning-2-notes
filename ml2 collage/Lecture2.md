# Linear SVM Classification
```mermaid
graph TD
    SVM["Support Vector Machine (SVM)"]

    SVM --> Linear["Linear SVM Classification"]
    SVM --> NonLinear["Non-linear SVM Classification"]

    Linear --> LargeMargin["Large Margin Classification"]
    Linear --> SoftMargin["Soft Margin Classification"]
    
    NonLinear --> PolynomialKernel["Polynomial Kernel"]
    NonLinear --> redial["radial basis function"]
```
1- Large Margin Classification 
it has some issues look [[lecture 1#Linear SVM Classification|Large Margin Classification: problems]]
2- soft Margin Classification 
it Allow margin violations we control the number of violation with **Hyperparameter c**
C: **Think of C as penalty for violations**
Low C for more violations -> decrease the overfitting
High C for fewer violations -> increate the overfitting
![[Pasted image 20260322140637.png]]

```python
import numpy as np
from sklearn import datasets
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

iris = datasets.load_iris()
X = iris["data"][:, (2, 3)]  # petal length, petal width
y = (iris["target"] == 2).astype(np.float64)  # Iris-Virginica

svm_clf = Pipeline((
    ("scaler", StandardScaler()),
    ("linear_svc", LinearSVC(C=1, loss="hinge")),
))

svm_clf.fit(X_scaled, y)

# Then, as usual, you can use the model to make predictions:
svm_clf.predict([[5.5, 1.7]])
# array([1.])
```
^linear svc ^bfc617


• Alternatively, you could use the SVC class, using SVC(kernel="linear", C=1),
but it is much slower, especially with large training sets, so it is not
recommended.

• Another option is to use the SGDClassifier class, with
SGDClassifier(loss="hinge", alpha=1/(m*C)). This applies regular Stochastic
Gradient Descent to train a linear SVM classifier. It does not converge as fast
as the LinearSVC class, but it can be useful to handle huge datasets that do
not fit in memory (out-of-core training), or to handle online classification
tasks.

# Nonlinear SVM Classification
Although linear SVM classifiers are efficient and work well in many cases,
many datasets are not even close to being linearly separable.
like for example 
![[Pasted image 20260322142146.png]]
this can't be separated by a single line 

we can sometimes solve this problem with adding more features such
as **polynomial features**; in some cases, this can result in a linearly
separable dataset.
![[Pasted image 20260322142313.png]]
right here we used a polynomial features a new feature $x_2 = x_1^2$
this way we made the problem linearly sparable

to implement this: 
```python
from sklearn.datasets import make_moons
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline

# Generate the moons dataset
X, y = make_moons(n_samples=100, noise=0.15, random_state=42)

# Create the pipeline with PolynomialFeatures, Scaling, and LinearSVC
polynomial_svm_clf = make_pipeline(
    PolynomialFeatures(degree=3),
    StandardScaler(),
    LinearSVC(C=10, max_iter=10_000, random_state=42)
)

# Fit the model
polynomial_svm_clf.fit(X, y)
```

or we use **Nonlinear SVM Classification**:
Adding polynomial features is simple to implement and can work great with all sorts of ML algorithms (not just SVMs), but at a low polynomial degree it
cannot deal with very complex datasets, and with a high polynomial
degree it creates a huge number of features, making the model too slow.

notice those are ways to handle non linear problems with SVM 
1- **Polynomial Kernel**
     - When using SVMs you can apply a mathematical technique called the kernel trick.
     - It makes it possible to get the same result as if you added many
	   polynomial features, even with very high-degree polynomials, without actually having to add them.
```python
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

poly_kernel_svm_clf = Pipeline((
    ("scaler", StandardScaler()),
    ("svm_clf", SVC(kernel="poly", degree=3, coef0=1, C=5))
))

poly_kernel_svm_clf.fit(X, y)
```
^ SVc code for Polynomial Kernel ^7a3294

the equation is ($(\gamma \mathbf{x}^T \ell + r)^d$)
where 
- **$\mathbf{x}^T \mathbf{x'}$ (The Dot Product):** This is the core of the equation. It measures how similar the two points are in their original space. If they point in the same direction, this value is high.
- **$\gamma$ (Gamma / Scale):** This is a scaling parameter. It controls how much influence the high-degree polynomials have. If $\gamma$ is large, the model becomes more sensitive to the interactions between features.
- **$r$ (`coef0` in Scikit-Learn):** This is the **independent term**. It shifts the values before they are raised to the power of $d$. It prevents the model from being overly influenced by high-degree terms when the values are small (near zero).
- **$d$ (`degree`):** This is the **degree** of the polynomial.
	- If $d=1$, it’s just a linear kernel.
	    
	- If $d=2$, it looks for quadratic relationships (curves like parabolas).
	    
	- If $d=3$, it looks for cubic relationships (S-shaped curves).

![[Pasted image 20260322144024.png]]

- **notice** when increasing the degree the model starts to overfit the data 
- If your model is overfitting, you might want to reduce the polynomial
  degree.
- Conversely, if it is underfitting, you can try increasing it.

2- **Adding Similarity Features**
Another technique to tackle nonlinear problems is to add features computed
using a similarity function that measures how much each instance resembles
a particular landmark.
![[Pasted image 20260322144527.png]]

$$\text{Gaussian RBF} = \exp\left(-\gamma \| \mathbf{x} - \ell \|^2\right)$$
- **$\mathbf{x}$**: Your data point.
- **$\ell$**: The "Landmark" (a fixed point in your data).
- **$\gamma$ (gamma)**: A bell-shape controller. A small $\gamma$ makes a wide, gentle bell; a large $\gamma$ makes a narrow, steep spike.
### How the "Bell" Works
The function outputs a value between **0 and 1**:
- **At the landmark ($\mathbf{x} = \ell$):** The value is **1**. You are perfectly "similar" to the landmark.
- **Far away from the landmark:** The value drops toward **0**. You have no similarity to it.

for example to solve this problem which in not linearly separable 
![[Pasted image 20260322150750.png]]

![[Pasted image 20260322150131.png]]

we take two landmarks 1, -2  with y = 0.3
x1 = –1: it is located at a distance of 1 from the first landmark, and 2 from
the second landmark.
Therefore, its new features are x2 = exp (–0.3 × $1^2$) ≈ 0.74
and x3 = exp (–0.3 × $2^2$) ≈ 0.30.
therefore it is new coordinates will be (0.74, 0.3)

-*you can see the problem is now linearly separable* 



