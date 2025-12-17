What is an episode, intuitively

In few shot learning, an episode is a synthetic mini task that mimics the real problem you will face at test time.

Instead of saying:

> “Here are 32 random samples, learn normally”

you say:

> “Here is a tiny classification problem. Solve it.”

Each episode asks the model:

> “Given k classes and only n examples per class, can you correctly classify new examples from those same classes?”

This is why episodes exist.

They force the network to learn how to compare, not how to memorize.