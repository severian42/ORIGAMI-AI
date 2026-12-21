# ORIGAMI · Relational intelligence for pretrained language models

**ORIGAMI is a lightweight relational intelligence framework for pretrained language models.** Measure, learn, reconstruct and manipulate relationships inside a model’s representations while its weights stay frozen.

**What does that buy you?** Show a coding assistant three examples of an API change. Ask it to apply the same change to a new call. ORIGAMI can build a target representation *before it sees any proposed patches*, then check which patch fits without changing the arguments.

Receiver-aware controls check when a proposed transformation helps, when it interferes with other behavior and when to preserve the original. Try roleplay, coding, model interoperability and document reading in the source examples. The source distribution includes a seven-task benchmark notebook for PyTorch and MLX. Fit small readers on a frozen SmolLM2 checkpoint or fine-tune separate copies and compare them on GLUE, SuperGLUE and ARC validation tasks.

Try **Refund test** in the Workbench. Two models each got four of eight first answers right on four example tickets in two orders. One always picked the second position. The other always picked Pending. Click **Swap order** to see the difference. Then use **Direction lab** to change a signal inside a model while keeping the prompt fixed.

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
        "Ticket 42. The refund was sent on Monday. Ticket 87 is still pending. "
        "Has the money for ticket 42 been sent yet?",
        ["Sent", "Pending"],
    )
    stages = result.inspect()
    print(stages["order_winners"], stages["edited_native"], result.answer)
    result.visualize("audit.html")
    result.export_evidence("evidence")
~~~

~~~sh
origami evidence verify evidence
origami evidence view evidence --html replay.html
~~~

Use fresh output paths. Full capture requires extra forward passes and parameter hashing. The HTML and raw evidence are sensitive. Ordinary model.reflect calls retain only a lightweight decision trace. The optional control experiment tests a specified target against competing labels and protected prompts. A passing mechanical check does not guarantee that the answer is correct.

The framework also includes portable inference, a separate relational compiler and optional training tools. See the source distribution for guides, examples, reproducible tests, supported model layouts and method limitations. Training extras may require a separate dependency environment.
