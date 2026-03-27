In Scikit-Learn, these three classes are different ways to implement Support Vector Machines (SVMs) and linear classifiers. While they can often achieve similar results, they use very different underlying math and "engines" to get there.

1- LinearSvc
	- It does not support the kernel trick, but it scales almost linearly with the number of training instances and the number of features. look at the code here [[Lecture2#^bfc617|LinearSvcExample]]
	- The algorithm takes longer if you require a very high precision. This is
	controlled by the tolerance hyperparameter ε tolerance [[Lecture2#Linear SVM Classification|c hyperparmaetyer]]
2- SVC
	- Supports the kernel trick.
	- It gets dreadfully slow when the number of training instances gets large (e.g., hundreds of thousands of instances), so this algorithm is best for small or medium-sized
	  nonlinear training sets
	- code example here [[Lecture2#^7a3294|SVC polynomial kernel]]
3- SGDClassifier
	- **Out-of-Core Support:** As your table shows, this is the only one that supports `partial_fit()`. You can feed it data in small chunks rather than all at once.
	- **How it mimics SVM:** If you set `loss='hinge'`, it behaves like a Linear SVM. If you set `loss='log_loss'`, it behaves like Logistic Regression.

| class         | time Complexity              | out  of core support | scalling required | kernel trick |
| ------------- | ---------------------------- | -------------------- | ----------------- | ------------ |
| LinearSVc     | O(m x n)                     | No                   | Yes               | No           |
| SGDClassifier | O(m x n)                     | Yes                  | Yes               | No           |
| SVC           | O($m^2$ x n) to O($m^3$ x n) | No                   | Yes               | no           |
Out Of core Support: when training over a **extremely** large dataset that doesn't fit in memory (Out-of-Core learning), out of core lets you feed it data in small chunks rather than all at once.

----------------------
*for the past two lectures we looked at SVM for classification but we can also use SVM for Regression*


# SVM For Regression

The trick is to reverse the objective: instead of trying to fit the largest possible street between two classes while limiting margin violations, SVMRegression tries to fit as many instances as possible on the street while limiting margin violations.

**let's explain more in classification our goal was:**
to reach "street" (margin) that stays as empty as possible. You want the different classes to stay on opposite sides of the street, and you try to keep the "gap" between them clear of data points.
our hyper parameter was **C** which represent the violation number
- Low C for more violations 
- High C for fewer violations 
**While In regression:** 
the goal is the exact opposite: **you want as many data points as possible to fit INSIDE the street.**
the hyperparameter (Epsilon ϵ) controls the width of the tube.
![[Pasted image 20260323151600.png]]
Notice: the larger the (Epsilon ϵ) the larger the margin 
### How Epsilon (ϵ) Controls the Model
- **The "Free" Zone:** Any data point that falls within the distance ϵ from the predicted line contributes **zero** to the loss function. The model says, "This is close enough; I don't need to adjust for this point."
- **The Support Vectors:** Only the points that fall **outside** this ϵ-wide tube are considered "errors." These are the only points the model uses to calculate its fit. These outliers are your **Support Vectors**.

**to summarize:**

| Feature         | SVM Classification                                  | SVM Regression                                                         |
| --------------- | --------------------------------------------------- | ---------------------------------------------------------------------- |
| Logic           | "Stay out of my margin!"                            | "Stay inside my tube!"                                                 |
| Ideal State     | An empty gap between classes.                       | A crowded tube full of data points.                                    |
| Support Vectors | The points that are **too close** or misclassified. | misclassified.The points that are **too far away** to fit in the tube. |
| Parameter       | **C** (Penalty for being in the gap).               | **ϵ** (The width of the "ignore" zone).                                |
large **ϵ** : leads to underfitting (because a lot of points will be ignored)
low **ϵ**: leads to overfitting (because no points are ignored)

code example: 
```python
from sklearn.svm import LinearSVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = [...] # a linear dataset
svm_reg = make_pipeline(StandardScaler(),
                        LinearSVR(epsilon=0.5, random_state=42))
svm_reg.fit(X, y)
```

# Non-Linear SVM For Regression
To tackle nonlinear regression tasks, you can use a kernelized SVM model(kernel trick). same as classification 

![[Pasted image 20260323153139.png]]
The SVR class is the regression equivalent of the SVC class, and the LinearSVR class is
the regression equivalent of the LinearSVC class.

The LinearSVR class scales linearly with the size of the training set (just like the
LinearSVC class), while the SVR class gets much too slow when the training set grows
large (just like the SVC class).

# Decision Tree

It has a hierarchical, tree structure, which consists of a root node, branches, internal
nodes and leaf nodes.
- Decision Trees are also the fundamental components of **Random Forests (RF)**, which are among the most powerful ML algorithms available

![[Pasted image 20260323153632.png]]
**How to Read the Tree:**
You always start at the very top (the **Root Node**) and follow the path that matches your data:
- **Step 1: Income (The Root)**
    - If Income is **High**, go left to the "Age" node.
    - If Income is **Medium**, go down to the "Student" node.
    - If Income is **Low**, go right to the "CR" (Credit Rating) node.
- **Step 2: The Conditions (Internal Nodes)**
    - Depending on where you landed, you answer the next question. For example, if you have High Income and your **Age** is 35, you follow the "31...40" path, which leads to a **Yes**.
- **Step 3: The Result (Leaf Nodes)**
    - The orange boxes at the end are called **Leaf Nodes**. They represent the final decision or prediction of the model.

Code: 
```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

iris = load_iris(as_frame=True)
X_iris = iris.data[["petal length (cm)", "petal width (cm)"]].values
y_iris = iris.target

tree_clf = DecisionTreeClassifier(max_depth=2, random_state=42)
tree_clf.fit(X_iris, y_iris)
```
max_depth: the max depth of the tree 

**Let's dive on how the Decision Tree actually works:**
the **Decision Tree** works by splitting you data until on of two conditions is reached: 
- you reach a state where there is no impurity data are separated with no overlapping 
OR
- you reach the max depth of the tree 

![[Pasted image 20260323160253.png]]

in this example: 
#### The First Split (Depth 0)
- **The Rule:** Is Petal Length ≤2.45 cm?
- **The Boundary:** This is the **thick vertical solid line** on the left.
- **The Result:** Everything to the left of this line is colored yellow. Notice how it perfectly captures all the **Iris Setosa** (gold dots). Because this area is "pure" (only contains one type of flower), the tree stops asking questions for this group.
##### 2. The Second Split (Depth 1)
- **The Rule:** Since the right side was "impure" (a mix of blue squares and green triangles), the tree asks another question: Is Petal Width ≤1.75 cm?
- **The Boundary:** This is the **thick horizontal dashed line**.
- **The Result:** * Below the line (blue area) is mostly **Iris Versicolor**.
    - Above the line (green area) is mostly **Iris Virginica**.
##### 3. Deepening the Tree (Depth 2 and beyond)
- The image mentions that if you increased `max_depth` to 3, the tree would add the **dotted lines** you see in the blue and green regions.
- It would try to "clean up" the mistakes (like that one blue square sitting in the green zone) by drawing even more lines.


Note: increasing the max depth of the tree leads to overfitting, because there will be no impurity so model is fitted to the data it has and can't generalize


# Hyperparameter Tuning
how a Decision Tree decides **where to split the data**. To find the best "question" to ask at each node, the model needs a way to measure how "messy" or "mixed up" a group of data is.

#### (Gini Impurity vs. Entropy)
##### Gini Impurity
It measures the frequency at which any element of the dataset will be mislabeled when it is randomly labeled.
##### Entropy
It is a measure of information that indicates the disorder of the features with the target.

![[Pasted image 20260323161722.png]]
#### **The Bottom Left Green Node (Depth 2)**
The image shows a specific calculation for this node to help you understand the math:
- **Total samples in node**: 54
- **Class breakdown**: 0 Setosa, 49 Versicolor, 5 Virginica.  the classes from the decision tree spliting 
- **The Math**:
    ![[Pasted image 20260323161814.png]]
- **Result**: 0.168 is quite low, meaning this node is _mostly_ pure Versicolor, but not quite perfect.
the lower the gimi the better it is indication that the splitting is done correctly.  
#### How decision tree uses Gini Impurity to choose the optimal splitting:

The Decision Tree’s only goal at every step is to **find the split that produces the lowest Gini Impurity in the resulting child nodes.** It searches through every feature (Petal length, Petal width, etc.) and every possible threshold value to find the one that "cleans up" the data the most.

At every node, the algorithm is faced with thousands of possible questions (e.g., "Is petal length < 2.1?", "Is petal length < 2.2?", "Is petal width < 0.5?").
It calculates the Gini Impurity for the resulting groups of **every single possible split**. It then chooses the one that **reduces the impurity the most**. This is called **Information Gain** (though technically, that term is usually used for Entropy, the concept is the same: reducing the mess).


# White Box Vs Black Box

- Decision Trees are fairly intuitive and their decisions are easy to interpret. Such
  models are often called white box models.
- In contrast, as we will see, SVM, RF, and neural networks (NN) are generally
  considered black box models. They make great predictions, and you can easily check
  the calculations that they performed to make these predictions; nevertheless, it is
  usually hard to explain in simple terms why the predictions were made.


![[Pasted image 20260323162744.png]]


