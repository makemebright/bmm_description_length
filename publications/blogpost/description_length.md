---
title: "How Many Bits Does It Take to Teach a Neural Network?"
lang: en
summary: "Blier and Ollivier use lossless label coding to compare transmitting a trained model with learning it from the message itself. The early predictions turn out to matter."
tags:
  - Minimum Description Length
  - Prequential Coding
  - Deep Learning
cover: images/label-codelengths.png
---

# How Many Bits Does It Take to Teach a Neural Network?

**Based on Léonard Blier and Yann Ollivier, “The Description Length of Deep Learning Models,” NeurIPS 2018.** [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3b712de48137572f3849aabd5666a4e3-Abstract.html) · [Full paper with appendices](https://arxiv.org/abs/1802.07044)

You and I have the same 60,000 MNIST training images in the same order. Only I have the labels. To send them all, I could treat every digit as equally likely and spend about **199 kbit**. Blier and Ollivier get that down to **4.10 kbit** with a neural network and a training procedure we both know. The network reaches 99.5% test accuracy, a separate measurement from the length of the message.

A million 32-bit weights alone cost 32 Mbit. So how can a large network help send a message measured in kilobits? The receiver decodes a few labels, trains on them, and uses the resulting predictor to decode the next batch. Each batch gives the receiver more examples to learn from.

![Percent of the uniform label code needed by prequential and switch coding. MNIST: 2.1% and 2.0%. CIFAR-10: 27.3% and 20.8%.](images/label-codelengths.png)

*Figure 1. Label codelength as a percentage of the uniform baseline. Percentages are calculated from the rounded lengths in Table 2 of the paper. Lower is shorter.*

## What exactly are we sending?

The message has to recover the **entire sequence of training labels** $y_{1:n}$, given the ordered inputs $x_{1:n}$. An uncertain prediction must still let the receiver recover the correct label. The code just spends more bits on that label if the model gave it little probability.

Suppose we have already agreed on a predictive distribution $p(y\mid x)$. The summed log-loss gives the ideal codelength in bits.

$$
L_p(y_{1:n}\mid x_{1:n})
= -\log_2 \prod_{i=1}^{n}p(y_i\mid x_i)
= -\sum_{i=1}^{n}\log_2 p(y_i\mid x_i).
$$

For a fixed input sequence, the product is a probability distribution over complete label sequences. Rounding each ideal sequence length up gives integer lengths that satisfy Kraft’s inequality, so a prefix code exists with less than one bit of rounding overhead for the entire sequence. In the uniform code, each of $K$ labels has probability $1/K$, giving $n\log_2 K$ bits. Both datasets have ten classes. [Paper, Proposition 1 and §§2.2–2.3](https://arxiv.org/pdf/1802.07044#page=3)

This is why accuracy alone is a poor guide to codelength. Two classifiers can both choose the right digit, but assigning it probability $0.9$ costs about $0.15$ bits and assigning it $0.4$ costs about $1.32$ bits. The decoder uses the full predictive distribution.

With a uniform label marginal, the expected saving over the uniform code is bounded by the mutual information between images and labels. The true conditional distribution reaches this bound for ideal codelengths. [Paper, §2.4](https://arxiv.org/pdf/1802.07044)

## What if we send the network first?

The most direct solution is a **two-part code**. Send the trained parameters, then code the labels using the shared network.

$$
L_{\mathrm{two\text{-}part}}=L_{\mathrm{param}}(\theta)+L_{p_\theta}(y_{1:n}\mid x_{1:n}).
$$

A million float32 weights cost about 193 times as much as the uniform CIFAR-10 label code, before sending a single label. Fewer bits per weight can help. The paper also compares compressed weights and training in a shared random subspace, where only the coordinates within that subspace need to be sent. For those comparisons, the authors could recover the cost of the parameters from prior work. They report that cost as a lower bound on the full two-part length. On CIFAR-10, the compressed-weight result still costs over 14,000 kbit for the weights alone. [Paper, Table 1 and Appendix B](https://arxiv.org/pdf/1802.07044)

### Paying for precision with a variational code

Suppose we agree on a prior distribution $\alpha$ over weights. Instead of transmitting one exact weight vector, use a distribution $\beta$ over weight vectors that make good predictions. Broader uncertainty can be cheap when the model makes similar predictions throughout that region. In a bits-back code, the sender uses some message bits to draw weights from $\beta$. The receiver decodes the weights and then the labels. With the full data available, the receiver can reconstruct $\beta$ and re-encode the weights under it to recover the bits used for the draw. The resulting ideal expected length is

$$
L_{\mathrm{var}}(\beta)
= \operatorname{KL}_2(\beta\Vert\alpha)
+ \mathbb{E}_{\theta\sim\beta}[L_{p_\theta}(y_{1:n}\mid x_{1:n})],
$$

where the subscript $2$ means the KL divergence is measured in bits. The first term is the net cost of specifying weights this way. The second pays for the labels under the sampled weights. Blier and Ollivier try Gaussian families, including a diagonal covariance for $\beta$. [Paper, §3.3 and Appendix C](https://arxiv.org/pdf/1802.07044)

There is a useful identity behind this comparison. With $D=(x_{1:n},y_{1:n})$, write $\pi_D$ for the exact Bayesian posterior under the same prior and likelihood, and $L_{\mathrm{Bayes}}$ for the negative log of the marginal likelihood of the labels. Bayes’ rule gives

$$
L_{\mathrm{var}}(\beta)
= L_{\mathrm{Bayes}} + \operatorname{KL}_2(\beta\Vert\pi_D).
$$

The variational length equals the Bayesian length when $\beta$ is the exact posterior. To see the order of the KL arguments, substitute the posterior proportional to the prior times the label likelihood into the logarithm in $\operatorname{KL}_2(\beta\Vert\pi_D)$. Equation (4.1) in the paper prints them in reverse. A long variational code could reflect a poor posterior approximation, an optimization problem, or a long exact Bayesian code. The experiments leave that question open. [Paper, §§3.3 and 4](https://arxiv.org/pdf/1802.07044)

## Prequential coding along the training curve

Start with a small block of uniformly coded labels. Once the receiver has decoded it, we can both train the same predictor on those image–label pairs. I use that predictor to encode the next block and the receiver uses it to decode the block. Only then can those labels enter the training set. In the one-label-at-a-time version, the predictive probabilities form a joint distribution.

$$
p_{\mathrm{preq}}(y_{1:n}\mid x_{1:n})
=\prod_{i=1}^{n}p(y_i\mid x_{1:i},y_{1:i-1}).
$$

Each factor sums to one over the next label given the already decoded labels. Summing from the last label backwards shows that the whole product is normalized. The code is therefore the same log-probability code as before, with a predictor that learns as the message arrives.

If the block boundaries are $0<t_1<\cdots<t_S=n$, let $\hat\theta_{t_s}$ denote the parameters obtained by training on the first $t_s$ examples. Then

$$
L_{\mathrm{preq}}
= t_1\log_2 K
-\sum_{s=1}^{S-1}\sum_{i=t_s+1}^{t_{s+1}}
\log_2 p_{\hat\theta_{t_s}}(y_i\mid x_i).
$$

The uniform block is counted once, following Algorithm 2. The recipe works because both sides can reproduce each fitted predictor from the decoded prefix. That requires a shared training algorithm, model architecture, block schedule, and reproducible randomness. Any of these that must be sent belongs in the message budget. [Paper, §3.4 and Algorithm 2](https://arxiv.org/pdf/1802.07044)

Here is a small example. With two classes, the first two labels cost two bits. If the predictor trained on them assigns probability $0.75$ to each of the next two correct labels, coding those two labels costs about $0.83$ bits. The ideal total is $2.83$ bits against four for the uniform code. If the early predictor had assigned each of those labels probability $0.1$, the second block alone would have cost about $6.64$ bits. The same mechanism that rewards learning quickly makes early overconfidence expensive. The paper also compares the prequential length with the training-set log-loss of the final model. The gap indicates how many bits the code can save if the receiver already has the fitted predictor.

## Where the savings come from

The numbers below come from Table 2. They are the lengths for the training labels, in kilobits, with the input images already available.

| Code | MNIST | CIFAR-10 |
| :-- | --: | --: |
| Uniform | 199 | 166 |
| Variational | 24.1 | 89.0 |
| Prequential | 4.10 | 45.3 |
| Switch | **4.05** | **34.6** |
| Self-switch | **4.05** | 34.9 |

The prequential models reach 99.5% test accuracy on MNIST and 93.3% on CIFAR-10. Table 1 of the paper reports a different MNIST variational result, 22.2 kbit. The table here uses Table 2 throughout. [Paper, Tables 1–2](https://arxiv.org/pdf/1802.07044)

### Why switching helps on CIFAR-10

A network that eventually predicts well can struggle when it has seen only a handful of labels. On CIFAR-10, the paper’s VGG-like model with augmentation and batch normalization starts beating the uniform code on individual blocks well before its cumulative length falls below the baseline. The better late predictions have to make up the bits already spent.

A **switch code** lets the sender pick a prediction strategy for each stretch of the message. A strategy may be uniform, come from a small network, or use a larger one trained on the available labels. The sender pays for communicating the schedule as well as the labels. If $\pi(s)$ is the agreed probability assigned to schedule $s$ and $p_s$ is its prequential distribution, the ideal bill is

$$
L_{\mathrm{switch}}(s)
= -\log_2 \pi(s)-\log_2 p_s(y_{1:n}\mid x_{1:n}).
$$

A switch is worthwhile when the improvement in label coding pays for the schedule. In **self-switching**, the candidates are checkpoints at different stopping times for the same architecture. Both sides can reconstruct the chosen checkpoint from the prefix they share.

On CIFAR-10, switching saves **10.7 kbit** relative to the ordinary prequential code, using the displayed values. Self-switching comes within **0.3 kbit** of the full switch result. On MNIST the difference is much smaller. The reported final test accuracies are identical across the three schedules on each dataset. The message lengths capture the cost of the predictions made along the way. [Paper, Figure 2 and Appendix E](https://arxiv.org/pdf/1802.07044)

## A control: random labels

Replace every label by an independent uniform draw from the ten classes, leaving the inputs fixed. There are $K^n$ equally likely label sequences and at most $2^m-1$ binary programs shorter than $m$ bits. Each such program on a fixed reference machine can print at most one label sequence from the shared inputs. By the paper’s counting bound, with probability at least $1-2^{-\delta}$, recovering the random labels requires at least $n\log_2 K-\delta-1$ bits.

A network can memorize a particular draw. The coding question is how the receiver learns which draw to reproduce. In the paper’s MNIST random-label experiment, the variational codelength approaches the uniform cost, while the true labels are compressed. The inputs help predict the real labels. For independent random labels, the receiver starts with the same uncertainty even after seeing the images. [Paper, Figure 1 and Appendix A](https://arxiv.org/pdf/1802.07044)

## What the comparison tells us

Parameter count describes how large a representation of a trained network can be. Prequential codelength describes how many bits a particular shared learner needs to reconstruct labels along the way. Replay makes that possible, and it can be expensive in computation: the receiver may have to train repeatedly. The measured length depends on the order of the examples, the block boundaries, and the learning procedure.

The shortest codes here come from a specific finite-sample experiment on two image datasets. Under classical regular-model assumptions, suitable two-part, Bayesian, and prequential codes can share the same leading asymptotic terms. The empirical gap in this paper remains interesting precisely because those equivalences give little guidance about these particular neural networks and training runs. [Paper, §4](https://arxiv.org/pdf/1802.07044)

For a prequential code, the useful comparison is between learning curves. A model that gets its probabilities right from a short prefix will save bits on many later blocks, even when another model eventually reaches the same test accuracy.

## References

- Léonard Blier and Yann Ollivier. *The Description Length of Deep Learning Models*. NeurIPS 2018. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3b712de48137572f3849aabd5666a4e3-Abstract.html) · [Full paper](https://arxiv.org/abs/1802.07044).
- A. P. Dawid. *Present Position and Potential Developments: Some Personal Views: Statistical Theory: The Prequential Approach*. Journal of the Royal Statistical Society, Series A, 1984. [DOI](https://doi.org/10.2307/2981683).
- Tim van Erven, Peter Grünwald, and Steven de Rooij. *Catching Up Faster by Switching Sooner: A Predictive Approach to Adaptive Estimation with an Application to the AIC–BIC Dilemma*. Journal of the Royal Statistical Society, Series B, 2012. [Preprint](https://arxiv.org/abs/0807.1005).
