# Haggle Week 2 - Finding Focus Time in Timelapses
This is my entry to [Haggle](https://haggle.hackclub.com]). The input is a timelapse with one frame a second,the output is the time that is unfocused. 

Best live score: **0.7106 F1**

## How the Model Works
The model scores every second seperately. It gets context from features that describe the current second and the rest of th evideo. 

### 1. Pixel Features
Each frame is shrunk down to 160x9 (for optimization) and the model recieves 396 features of the video, including:
- Activity: How much has changed since the last second, and how much of the sceen
- Unusualness: How far off this second is fom the rest of the video, and how the jumps compare from 3, 10, and 30 seconds before and after
- Appearence: How bright, how much contrast, how colorful, how much white and black, how much fine detial, a histogram, and a 8x5 thumnnail. 
- Position: How far into the video it is, how much is left, how long the video is.
- Context: A lot of these features are also averaged over nearby seconds and the whole video

### 2. CLIP features 
[CLIP, specifically a version of ViT-B-32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) turns a picture into 512 numbers that describe whats in it. 
I use: 
- The numbers from the middle of the screen provided by Haggle
- The numbers from the left and right sides of the screen, which I ran personally, every 2 seconds of video. 

[PCA (Principal component analysis)](https://www.ibm.com/think/topics/principal-component-analysis) then compresses the 512 numbers to 64 in the middle and 32 on either side. I added a [moving average](https://en.wikipedia.org/wiki/Moving_average), and meauseres of how different each moment is from the usual in the video and from seconds before and after.

## Model team
The below models are used in combination to give a probability that each second are off topic. The five votes are used in a [logistic mean](https://en.wikipedia.org/wiki/Logit) where probabilities are converrted to log-odds, averaged, and then converted back. All 5 models get the same 948 features (different numbers to describe whats going on) and return a liklihood that the second is off topic. They each learn differently, so they make differnet mistakes. The point of the team is that hopefully, we minimize mistakes by having many models with different strenghts and weaknesses. 

### What is a tree model?
All five models mentioned below are tree models. Understanding tree models are vital to understanding how my project works.

The way tree models work are by buildinag huge amounts of small decision trees, one after another. Each decision tree asks a few yes/no questions (e.g "did less than 0.1 of the screen change?"), and changes the probability up or down of the second being marked as off topic very slightly. Each decision tree is called a tree, and each outcome is called a leaf. 

### Models 1-2: LightGBM
[LightGBM](https://lightgbm.org/) is a tree model, functioning as above. Each one has 500 trees with up to 31 outcomes each. 

The first LightGBM model serves as a base maodel, somthing that gives a broad probability, but somthing that can be averaged with the rest of the models for a better idea.

The second one does the same thing, but with a new random seed. This means it generates differnt random rows and columns.

### Model 3: Person-bagged LightGBM
This is a training method rather than a treee. Each of 4 copies of LightGBM learns from a random 60% of people, and their answers are averaged. A pattern learned from a certain persson's videos are counted less because of this, reducing false identifications from mis-training. 

### Model 4: Scikit-Learn Boosting
[Scikit-learn](https://scikit-learn.org/stable/) is a python library that supplies numerous tools for machine learning. The main tool I use from it is called "HistGradientBoostingClassifier". Heres how it works:
1. Binning: It goes through a process called [binning](https://en.wikipedia.org/wiki/Data_binninghttps://en.wikipedia.org/wiki/Data_binning), sorting each coluimn's value into up to 255 bucketsm so finding good questions is fast.
2. Growth: It splits whichever leaf improves predicitions the most, so a tree goes down that side far more than another. 

This model is quite simular to LightGBM. The main difference is that it considers every columns and every row, while LightGBM just samples them. It also a samller amount of trees (300) with up to 31 leaves. 

### Model 5: CatBoost
[CatBoost](https://catboost.ai/docs/en/) is another machine learning algorithm and open source python library. 

The biggest way it is different is because it generates symmetric trees. That means that at every level of a decision tree, it asks the same question. So at 6 levels, it asks 6 questions but has 64 different leaves. This lets each tree be more restricted, so it makes different mistakes. That is the goal of the model team. 

### Boosting

All five build trees one at a time. So, they each correct errors from eachoither. Each correction is super small, meaning each tree can't influence anything that largely. 