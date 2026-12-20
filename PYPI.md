# ORIGAMI · Local relational intelligence

**Which changes inside a frozen model actually reach its answer?** ORIGAMI lets you measure hidden states, test a temporary intervention and inspect the evidence on your own machine.

Install the base package for offline reports and the recorded workbench. Use a virtual environment with Python 3.11 or 3.12.

~~~sh
python -m pip install origami-local
origami ui
origami evidence --help
origami accept --help
~~~

Install the Transformers backend for supported dense checkpoints, or the MLX backend on Apple Silicon.

~~~sh
python -m pip install 'origami-local[hf]'
# For MLX in a separate environment
python -m pip install 'origami-local[apple]'
~~~

Use a local model directory with weights and tokenizer. The example does not download a checkpoint.

~~~python
import origami

with origami.autonomous("/path/to/checkpoint") as model:
    result = model.audit(
        "Iris arrived after Chen. Noor arrived after Iris. Who was last?",
        ["Iris", "Chen", "Noor"],
    )
    print(result.answer, result.verify())
    result.visualize("audit.html")
    result.export_evidence("evidence")
~~~

~~~sh
origami evidence verify evidence
origami evidence view evidence --html replay.html
~~~

Use fresh output paths. Full capture requires extra forward passes and parameter hashing. The HTML and raw evidence are sensitive. Ordinary model.reflect calls retain only a lightweight decision trace. The optional control experiment tests a specified target against competing labels and protected prompts. A passing mechanical check does not guarantee that the answer is correct.

The framework also includes portable inference, a separate relational compiler and optional training tools. See the source distribution for guides, examples, reproducible tests, supported model layouts and method limitations. Training extras may require a separate dependency environment.
