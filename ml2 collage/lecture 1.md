# machine learning types based on supervision

1- **supervised learning** 
given training data + desired output 
 - **classification** 
   uses an algorithm to accurately assign test data into specific categories.
   Classification: is a process of finding a function which helps in dividing the
dataset into classes
 - **regression** 
   Regression is a process of finding the correlations between variables. It
   helps in predicting the continuous variables
   We can use regression models for all sorts of tasks that require a numeric
   output.
--------------------------------------
 2- Unsupervised learning
 given: training data (without desired outputs)
- clustering
- Dimensionality Reduction
- Visualization
- Anomaly Detection
- Association Rules
-----------------------------------------------
3- **Semi-supervised learning**
Given: training data + a few desired outputs
- Semi-supervised learning is a branch of ML that combines supervised and
  unsupervised learning by using both labeled and unlabeled data to train
  models.
- Since labeling data is usually time-consuming and costly, you will often have
  plenty of unlabeled instances, and few labeled instances. Semi-supervised
  learning algorithms can deal with data that’s partially labeled.
-----------
4- **Self-supervised learning**
The model generates its own labels from the input data.
- It involves generating a fully labeled dataset from a fully unlabeled one.
- Example: to predict one part of an image given another part (computer vision), or
  for text, to predict the next word in a sentence (NLP).
-------------
5-**Reinforcement learning**
Rewards from sequence of actions
- It focuses on enabling machines to learn by interacting with an environment to
  achieve specific goals.
- Unlike traditional supervised and unsupervised learning, where models are trained
  on static datasets, RL agents learn from experience through a continuous process
  of trial and error.



##  machine learning types based on Generalization
categorize machine learning systems is by how they generalize.

1- **Instance-Based**
- Instance-based learning is a type of machine learning where the model learns from
  examples and stores them in memory.
- Example: KNN algorithm.
------
2- **Model-Based Learning**
- Model-based learning involves creating a mathematical model that can
  predict outcomes based on input data.
- The model is typically created using statistical algorithms such as linear regression, logistic
  regression, decision trees, and neural networks.
------- 

#  machine learning types based on Learning 
classify ML systems  whether or not the system can learn incrementally from the incoming data.
1- **Batch Learning**
- The system is incapable of learning incrementally: it must be trained
  using all the available data.
- This will generally take a lot of time and computing resources, so it is
  typically done offline.
2- Online Learning
- In online learning, you train the system incrementally by feeding it
  data instances sequentially, either individually or in small groups called
  mini-batches.
- Each learning step is fast and cheap, so the system can learn about new
  data on the fly, as it arrives.


# SVM
SVM is a famous supervised machine learning algorithm used for
classification as well as regression algorithms. However, mostly it is
preferred for classification algorithms. It basically separates different target
classes in a hyperplane in n-dimensional or multidimensional space.

SVM: maximize the margin
Margin is twice the absolute value of distance b of the closest example to
the separating hyperplane.
![[Pasted image 20260322112202.png]]

# Linear SVM Classification
Large Margin Classification: problems
1- sensitive to the feature scales
![[Pasted image 20260322112718.png]]2- sensitive to outliers
![[Pasted image 20260322112920.png]]

3- it only works if the data is linearly separable
![[Pasted image 20260322113029.png]]