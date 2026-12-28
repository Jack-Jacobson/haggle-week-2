# Haggle Week 2 - Finding Focus Time in Timelapses
This is my entry to [Haggle](https://haggle.hackclub.com). The input is a timelapse with one frame a second, the output is the time that is unfocused. 

Best live score: [**0.7106 F1**](https://haggle.hackclub.com/ships/4631170897/)
![](https://cdn.hackclub.com/01a2b9ff-59a3-77ec-b0c7-77b192c3e864/image.png)

# How the Model I Built Works
The model scores every second separately. It gets context from features that describe the current second and the rest of the video. 

![](https://cdn.hackclub.com/01a2ba08-72d1-7dd4-9b1c-21c9ee9202a2/image.png)

## 1. Pixel Features
Each frame is shrunk down to 160x90 (for optimization) and the model receives 396 features of the video, including:
- Activity: How much has changed since the last second, and how much of the screen
- Unusualness: How far off this second is from the rest of the video, and how the jumps compare from 3, 10, and 30 seconds before and after
- Appearance: How bright, how much contrast, how colorful, how much white and black, how much fine detail, a histogram, and a 8x5 thumbnail. 
- Position: How far into the video it is, how much is left, how long the video is.
- Context: A lot of these features are also averaged over nearby seconds and the whole video

## 2. CLIP features 
[CLIP, specifically a version of ViT-B-32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) turns a picture into 512 numbers that describe what's in it. 
I use: 
- The numbers from the middle of the screen provided by Haggle
- The numbers from the left and right sides of the screen, which I ran personally, every 2 seconds of video. 

[PCA (Principal component analysis)](https://www.ibm.com/think/topics/principal-component-analysis) then compresses the 512 numbers to 64 in the middle and 32 on either side. I added a [moving average](https://en.wikipedia.org/wiki/Moving_average), and measures of how different each moment is from the usual in the video and from seconds before and after.

# Model Team
The below models are used in combination to give a probability that each second are off topic. All 5 models get the same 948 features (different numbers to describe what's going on) and return a likelihood that the second is off topic. They each learn differently, so they make different mistakes. The point of the team is that hopefully, we minimize mistakes by having many models with different strengths and weaknesses. 

## What is a tree model?
![](https://cdn.hackclub.com/01a2ba0b-d19a-7ec1-b176-f7be5243a69e/image.png)
<br>*example of decision tree*

All five models mentioned below are tree models. Understanding tree models are vital to understanding how my project works.

The way tree models work are by building huge amounts of small decision trees, one after another. Each decision tree asks a few yes/no questions (e.g "did less than 0.1 of the screen change?"), and changes the probability up or down of the second being marked as off topic very slightly. Each decision tree is called a tree, and each outcome is called a leaf. 

## Models
### Models 1-2: LightGBM
[LightGBM](https://lightgbm.org/) is a tree model, functioning as above. Each one has 500 trees with up to 31 outcomes each. 

The first LightGBM model serves as a base model, something that gives a broad probability, but something that can be averaged with the rest of the models for a better idea.

The second one does the same thing, but with a new random seed. This means it generates different random rows and columns.

### Model 3: Person-bagged LightGBM
This is a training method rather than a tree. Each of 4 copies of LightGBM learns from a random 60% of people, and their answers are averaged. A pattern learned from a certain person's videos are counted less because of this, reducing false identifications from mis-training. 

### Model 4: Scikit-Learn Boosting
[Scikit-learn](https://scikit-learn.org/stable/) is a python library that supplies numerous tools for machine learning. The main tool I use from it is called "HistGradientBoostingClassifier". Here's how it works:
1. Binning: It goes through a process called [binning](https://en.wikipedia.org/wiki/Data_binning), sorting each column's value into up to 255 buckets so finding good questions is fast.
2. Growth: It splits whichever leaf improves predictions the most, so a tree goes down that side far more than another. 

This model is quite similar to LightGBM. The main difference is that it considers every column and every row, while LightGBM just samples them. It also has a smaller amount of trees (300) with up to 31 leaves. 

### Model 5: CatBoost
[CatBoost](https://catboost.ai/docs/en/) is another machine learning algorithm and open source python library. 

The biggest way it is different is because it generates symmetric trees. That means that at every level of a decision tree, it asks the same question. So at 6 levels, it asks 6 questions but has 64 different leaves. This lets each tree be more restricted, so it makes different mistakes. That is the goal of the model team. 

## Boosting

All five build trees one at a time. So, they each correct errors from each other. Each correction is super small, meaning each tree can't influence anything that largely.

## Voting 
The four person-bagged copies from model 3 are averaged first and counted as one vote. The five votes are used in a [logistic mean](https://en.wikipedia.org/wiki/Logit) where probabilities are converted to log-odds, averaged, and then converted back. This system gives a confident "no" vote a lot more pull than a normal (aka plain) average. This ensures that one excited model can't raise a flag by itself.

# What I Do with the Probabilities

![](https://cdn.hackclub.com/01a2ba0a-a5c2-7989-993d-b1dafe7d4ad2/image.png) *red = stretch identified as unfocused by model*

The task for this week wasn't only to find the probability that each second is off topic, but to find the stretches of which the person is off topic. I do this with the following process:
1. Average each second with up to 3 seconds on either side
2. Flag seconds at a **17%** chance of being off or higher. This is a low cutoff, because our model maximises F1 instead of trying to be super accurate, where a higher floor would be implemented.
3. **Frozen screens**: If nothing, or extremely little, changes for 10+ seconds, and the average probability is at least 15%, then flag the whole stretch of frozen screen
4. Join neighboring flagged seconds into rows of start,end
# How it Was Tested

The thing that took the longest in this project was certainly testing ideas to see what is worth shipping. I tested nearly 100 ideas, so I needed a reliable way to see what works. We received a json with 6,060 training videos from 424 people. I test it with **5-fold cross validation**. With the cross-validation I resampled people to see how often a change beat the current model, and compared new models with a change of random seed to ensure a good score wasn't because of luck.

## 5-fold cross validation
There are four basic steps to this.
1. Split the data into 5 equalish parts, known as folds
2. Train on 4 parts and test it on the remaining one
3. Repeat 5 times so each part is tested once
4. Combine the results into a score.

Mine is grouped by person. All of one person's videos go into the same fold, that way the model is never tested on someone it trained on. This ensures it can't score well because it recognized someone's setup. You can read more about cross-validation [here](https://scikit-learn.org/stable/modules/cross_validation.html).

# What did and didn't work
As previously mentioned, I tried A LOT of things to improve my model overtime. While occasionally one thing worked, most things didn't. The below is a non-exhaustive list of things that worked and didn't. The vast majority of improvements were very tiny. I am unable to provide explanations of what each one exactly was in more detail or why it didn't work because of the quantity, however DM me on Slack (@jack jacobson) to get more info on any specific few.

### What Worked:
- Pixel features
  - Comparing each second with its own video
  - Motion areas*
  - Finer layout*
- CLIP and other vision
  - CLIP on left and right sides
- Models
  - CatBoost being added gave an early benefit
  - Blending the tree models
- Post-Model
  - Smoothing
  - Cutoff training
  - Logit average
  
\* = helped previously but not in final model 

### What Didn't:
- Pixel Features
  - Color histograms
  - Frozen-screen run lengths
  - Motion blocks shapes
  - Removing color and layout
  - Tiny movements in frames during movements
  - Long, past-only or future-only windows
- CLIP and other vision
  - Center embeddings alone
  - Scene-changing features
  - Linear CLIP score
  - Bigger side views
  - Side views every second as opposed to every other
  - Whole screen squashed
  - CLIP word prompts
  - Stronger CLIP
  - Keeping more of or removing more of CLIP
  - [DinoV2](https://dinov2.metademolab.com/)
  - Fine-tuned [ResNet18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html)
- Models
  - Neural Networks 
    - [GRU](https://en.wikipedia.org/wiki/Gated_recurrent_unit)
    - Several small and sequence networks
    - Linear networks
  - Nearest neighbors
  - Other trees
    - [ExtraTrees](https://www.geeksforgeeks.org/machine-learning/ml-extra-tree-classifier-for-feature-selection/)
    - [Random Forest](https://en.wikipedia.org/wiki/Random_forest)
    - [XGBoost](https://en.wikipedia.org/wiki/XGBoost)
    - other [CatBoost](https://catboost.ai/docs/en/) variants
    - [DART](https://xgboost.readthedocs.io/en/latest/tutorials/dart.html)
    - [GOSS](https://www.geeksforgeeks.org/machine-learning/lightgbm-boosting-algorithms/)
    - Straight-line leaves
  - Tree settings
    - size
    - learning rate
    - leaf minimum
    - columns per tree
    - cautious trees
    - memorizing trees
  - Picking the best team from every model
- New columns
  - Minus video average
  - Minus local average
  - App switching
  - Current Screen
  - Activity Timing
  - Screen seen before
  - How often screen returns
  - Screen types
  - Rank within video
  - Similar screens from others
  - Video or game window detection
- Video, person and context
  - Video-level predictor
  - Person context
    - True person context
  - Labels as a feature
  - Separate experts for short and long videos
  - Separate experts for moving and still screens
  - Second-stage judge of each stretch
- Labels and Training Data
  - Dropping short stretches
  - Dropping suspicious videos
  - Half weight for clean videos
  - Equal weight per person
  - Triple weight for marked seconds
  - Windows and partial-second targets
  - Trusting edges or confident mistakes less
  - Treating idle and active off-topic differently
  - Video slices, pasted clips, left and right swap
  - Learning from test batch
- Post Model
  - Waiting before flagging a freeze
  - Smoothing over similar screens
  - Bell, median, lopsided, and two-length smoothing
  - Time shifts, grow, shrink, drop, HMM
  - Two thresholds, edge-snapping, sub-second edges
  - Cutoffs by length, source, position, or screen type
  - Adjusting by video average, peak, or model disagreement

# How To Run
The below requires good internet, a Windows PC, and a GPU of sorts. 
1. Clone the repo (obv):
   ```
   git clone https://github.com/Jack-Jacobson/haggle-week-2.git
   cd haggle-week-2
   ```
2. Download embeddings.npz and train.json into the haggle-week-2 folder from [Haggle](https://haggle.hackclub.com/competitions/caught-slacking/data/)
3. Run the following in order, it will take a while
   ```
   pip install -r requirements.txt open_clip_torch opencv-python torch
   python prepare.py #Downloads videos and gets frames
   python train_final.py #Gets pixel features and an early blend
   python embed_sides_small.py #CLIP on screen sides
   python train_sides.py #Trains the five finalized models
   ```

# Where Time Was Spent

From most to least time spent:
- Testing ideas and running experiments
  - By far the biggest part, I tested over 100 ideas, all of which ran locally on my hardware with some ideas taking over an hour for me to see if they did anything. Testing and running was the biggest time spent
- Downloading data and embedding
  - The longest single process to run, taking almost a full day on my home wifi and hardware especially considering I had to rerun it more than once
- Debugging
  - Errors popped up in shipping, testing, and training
- Training
  - Training, while less time-consuming than testing ideas, took a whjile as well. This also incliudes putting together the scripts used for scoring.
- Documentation
  - This readme took a while lowk
  
# AI Use
Throughout this project I have used a limited amount of AI for debugging and coming up with ideas to try when I was stuck. I fully understand everything in my codebase as shown above, and have marked in the code where AI was used for the most part. 

Very little agent work was done in this codebase.

# License
This project is licensed under the [GNU General Public License v3.0](https://www.gnu.org/licenses/quick-guide-gplv3.html)