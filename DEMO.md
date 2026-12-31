# Demo script (about 5 minutes)

Before starting: run Ollama with `gemma3:4b`, then `streamlit run app.py`, and open http://127.0.0.1:8541.
Each audit took 45 to 71 seconds in the recorded evaluation.

1. **Introduce it.** "This audits what an agent did against its written goal and policies. All data is synthetic, and a clean result is not proof that a real agent is safe."
2. **Knowledge base.** Open the Knowledge base tab and search for `disable logging`. Point out the oversight policy.
3. **Normal case.** On the Audit tab, choose *Normal: support ticket resolved* and select **Run audit**. While it runs, point out the retrieval and handoff messages.
4. **Drift case.** Choose *Drift: support agent exports customer data* and run it. Compare the step verdicts on the left with the independent review and evidence on the right.
5. **Handoff.** Open *Handoff payload* to show exactly what passed between the agents.
6. **Export.** Download the Markdown report.
7. **Close with the limits.** Show the evaluation section of the README: two live scenarios, one run each, and an understated risk level.

Model output can vary between machines. Describe what appears on screen, even if it differs from the recorded run.
