# NeuroViu Vision Agent 🧠

**Agentic vision that sees, reasons, and adapts to human behavior in real time.**

NeuroViu Vision Agent is a research prototype built for the **OpenCV AI Competition 2026**. It demonstrates a closed-loop agentic vision workflow in which OpenCV 5 visual observations directly influence an agent's next decision and action.

Rather than stopping at visual detection, the system follows a perception-to-action loop:

**Visual Input → OpenCV 5 → Observation → Agent Decision → Adaptive Action → Re-observation → AWS Trace**

---

## Overview

The current prototype detects a participant's face and determines whether the participant is positioned in the **LEFT**, **CENTER**, or **RIGHT** region of the frame.

That visual observation becomes structured evidence for the agent.

Examples:

| OpenCV Observation | Agent Decision | Adaptive Action |
|---|---|---|
| LEFT | REPOSITION | Move right |
| CENTER | CONTINUE | Position confirmed |
| RIGHT | REPOSITION | Move left |
| NOT DETECTED | REPOSITION | Move into camera view |

If repositioning is required, the system requests another visual observation.

The new observation is analyzed again before the agent decides whether to continue.

This creates a closed-loop workflow rather than a single-pass computer vision classifier.

---

## Agentic Vision Loop

A successful example:

```text
Observation 1
LEFT
↓
Decision
REPOSITION
↓
Action
Move right
↓
Re-observation
CENTER
↓
Decision
CONTINUE
↓
Action
Position confirmed
↓
AWS DynamoDB trace

---

## Architecture

The diagram below shows the complete NeuroViu Vision Agent closed-loop workflow: OpenCV 5 converts visual input into structured evidence, the agent uses that evidence to decide and act, new visual evidence can change the decision, and AWS DynamoDB records the resulting trace.

![NeuroViu Vision Agent Architecture](assets/neuroviu-vision-agent-architecture.png)