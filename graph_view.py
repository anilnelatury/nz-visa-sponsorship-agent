"""
graph_view - Save a picture of the graph

A graph is much easier to follow when you can look at it. Every lab calls
show() after compiling, which saves a PNG right next to the lab file.

Open the picture beside the code and the shape of the workflow is obvious:
the branches, the joins, and the arrows that point backwards.

The drawing is done by a free web service, so it needs internet and takes a
couple of seconds. If it cannot reach the service, the lab prints a simple
text diagram instead and carries on. Nothing depends on the picture.

To skip the pictures entirely, add this line to your .env file:

    SAVE_GRAPH_IMAGES=false

You do not run this file. The labs import it.
"""

import os

from dotenv import load_dotenv

load_dotenv()

SAVE_IMAGES = os.getenv("SAVE_GRAPH_IMAGES", "true").strip().lower() != "false"
# The pictures are saved next to the lab files, so you see them straight away.
IMAGE_FOLDER = os.path.dirname(os.path.abspath(__file__))


def show(graph, title="The graph", image_name=None):
    """
    Save the compiled graph as a PNG you can open.

    image_name : the file to write, for example "01_nodes_and_edges.png".
    """
    print("")

    if image_name is None or SAVE_IMAGES is False:
        print(title + ": (pictures are switched off)")
        print("")
        return

    path = os.path.join(IMAGE_FOLDER, image_name)
    print("Drawing " + title.lower() + "...")

    try:
        picture = graph.get_graph().draw_mermaid_png()
        handle = open(path, "wb")
        handle.write(picture)
        handle.close()
        print("Saved. Open " + image_name + " to see it.")
    except Exception:
        # No internet, or the drawing service is busy. Show a text version so
        # the lab still makes sense, then carry on.
        print("Could not draw the picture, so here it is as text:")
        print("")
        try:
            print(graph.get_graph().draw_ascii())
        except Exception:
            print(graph.get_graph().draw_mermaid())

    print("")
