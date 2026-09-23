from google import genai
from dotenv import load_dotenv
import os
import base64


# -------------------------
# Load environment
# -------------------------

load_dotenv()


# -------------------------
# Gemini client
# -------------------------

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# -------------------------
# Image generation prompt
# -------------------------

prompt = """
Create a clean educational diagram explaining
the human proprioception system.

Show:
- Muscle spindle
- Golgi tendon organ
- Sensory signals
- Muscle
- Spinal cord
- Feedback loop

Use a simple professional scientific
infographic style with clear labels.
"""


# -------------------------
# Generate image
# -------------------------

interaction = client.interactions.create(

    model="gemini-3.1-flash-image",

    input=prompt,

    response_format={
        "type": "image",
        "aspect_ratio": "16:9",
        "image_size": "1K"
    }
)


# -------------------------
# Save generated image
# -------------------------

generated_image = interaction.output_image


if generated_image:

    image_data = base64.b64decode(
        generated_image.data
    )

    with open(
        "generated_image.png",
        "wb"
    ) as f:

        f.write(image_data)

    print(
        "Image generated successfully!"
    )

    print(
        "Saved as: generated_image.png"
    )

else:

    print(
        "No image was generated."
    )