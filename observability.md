
# Agentic AI Observability

**Table of Contents:**

- [Metrics Types](#metrics-types)
    - [Latency Metrics](#latency-metrics)
    - [Accuracy and Faithfulness](#accuracy-and-faithfulness)
    - [Resource Utilization](#resource-utilization)
    - [Errors and Faults](#errors-and-faults)
- [F1-Score](#f1-score)
    - [Where F1 fits](#where-f1-fits)

## Metrics Types

### Latency Metrics

- **Time To First Token (TTFT)**: The delay before the agent produces its initial response token after receiving a request.
- **Tokens Per Second (TPS) / Output Throughput**: The rate at which the agent generates response tokens over time.
- **End-to-End Latency**: The total time elapsed from the user’s request to the completion of the agent’s full response.
- **Component Latency**: The duration of individual processing steps, such as:
  - Plan Generation
  - Reasoning
  - Tool Calls
  - Database Queries (including vector database lookups)
  - Retriever Calls

### Accuracy and Faithfulness:

- **Task Completion Rate**: The percentage of assigned tasks that the agent successfully completes.
- **Accuracy/Relevance**: The correctness and relevance of responses that rely on retrieved information (RAG), with specific metrics for retriever performance including precision, recall, and F1-score.
- **Faithfulness**: How well the agent’s responses adhere to the provided source information, particularly in RAG scenarios.
- **Correctness**: The validity of outputs from individual reasoning steps or executed tools.

### Resource Utilization:

- **Consumption of GPU, CPU, and memory during agent operation**.

### Errors and Faults:

- **Fault Rate**: The frequency of errors or failures within specific agent components or workflows (e.g., plan generation, tool calls, database access).
- **Timeout Rate**: The number of operations that exceed their allocated time limit, categorized by component (e.g., tool call timeouts, retriever timeouts).

---
## F1-Score

The **F1 score** is a classification metric that combines precision and recall into a single number using their harmonic mean.[1][2]

$$
\text{Formally, with precision } P \text{ and recall } R,\\
F1 = 2 \times \frac{P \times R}{P + R}
$$

It is most useful when classes are imbalanced and you care about balancing false positives and false negatives rather than raw accuracy.[2][5]

In F1, **recall** measures “how many of the actual positives the model successfully caught.”

Formally, 

$$
\text{Recall} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}
$$

- High **recall** ⇒ the model misses few real positives (few false negatives).
- Low **recall** ⇒ many true positives are missed, even if the ones it predicts are correct.



## Where F1 fits
In agentic AI observability, **F1 is a correctness metric for specific sub-tasks inside the agent**, not the whole agent end‑to‑end.

- **Classification-style steps**:  
  - Intent detection, tool selection, routing, safety filters, label assignment, etc.[1][2]
  - Here you log ground-truth labels vs. agent decisions and compute precision, recall, F1 to see how often the agent “chose the right class.”[3][1]

- **Extraction/decision subtasks**:  
  - Entity extraction, slot filling, boolean decisions (approve/deny, escalate/not), RAG “is this passage relevant?” classification.  
  - F1 tells you how well the agent balances missing things (false negatives) vs. over‑triggering (false positives).[4][5][1]

## Why it matters for agentic observability

- It provides a **quantitative, automatable KPI** per step (e.g., “tool-call classifier F1 = 0.82”) that you can trend, alert on, and compare across versions.[6][7]
- Alongside task‑success rate, latency, cost, etc., F1 is one of the **core metrics** to monitor for internal agent decisions where you have labeled ground truth.[8][9][10]

[1](https://arize.com/blog-course/f1-score/)
[2](https://machinelearningmastery.com/llm-evaluation-metrics-made-easy/)
[3](https://sparkco.ai/blog/measuring-agent-accuracy-a-comprehensive-guide)
[4](https://encord.com/blog/f1-score-in-machine-learning/)
[5](https://galileo.ai/blog/f1-score-ai-evaluation-precision-recall)
[6](https://www.aryaxai.com/article/from-metrics-to-minds-rethinking-observability-in-the-age-of-ai-agents)
[7](https://www.aiprime.global/blog/top-metrics-to-track-when-measuring-agentic-ai-performance)
[8](https://www.mckinsey.com/capabilities/quantumblack/our-insights/one-year-of-agentic-ai-six-lessons-from-the-people-doing-the-work)
[9](https://www.ibm.com/think/topics/ai-observability)
[10](https://www.getmaxim.ai/articles/ai-agent-evaluation-metrics-strategies-and-best-practices/)
[11](https://docs.nvidia.com/ai-enterprise/planning-resource/ai-factory-white-paper/latest/agentic-ai-in-the-factory.html)
[12](https://datasciencedojo.com/blog/understanding-f1-score/)
[13](https://www.lightly.ai/blog/f1-score)
[14](https://www.v7labs.com/blog/f1-score-guide)
[15](https://www.linkedin.com/pulse/evaluating-large-language-models-llms-standard-set-metrics-biswas-ecjlc)
[16](https://www.evidentlyai.com/ranking-metrics/precision-recall-at-k)
[17](https://tutorialsdojo.com/understanding-f1-score-in-machine-learning/)
[18](https://learn.microsoft.com/en-us/azure/ai-foundry/concepts/observability?view=foundry-classic)
[19](https://www.dremio.com/wiki/precision-and-recall/)
[20](https://www.geeksforgeeks.org/machine-learning/f1-score-in-machine-learning/)
[21](https://www.enkefalos.com/ai/llm-evaluation-metrics/)
