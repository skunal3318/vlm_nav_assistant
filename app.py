import io
import time
from io import BytesIO

import requests
import streamlit as st
from PIL import Image

import torch
from transformers import BlipProcessor, BlipForQuestionAnswering


@st.cache_resource
def load_blip_vqa():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
    model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base").to(device)
    return processor, model, device


processor, model, device = load_blip_vqa()


def load_image_from_any(source):
    """Load an image from upload, path, or URL into a PIL.Image."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")

    if isinstance(source, bytes):
        return Image.open(io.BytesIO(source)).convert("RGB")

    if isinstance(source, str):
        if source.startswith(("http://", "https://")):
            resp = requests.get(source)
            resp.raise_for_status()
            return Image.open(BytesIO(resp.content)).convert("RGB")
        else:
            return Image.open(source).convert("RGB")

    raise ValueError("Unsupported image source type")


def answer_question_on_image(image, question: str, max_new_tokens: int = 20):
    """Run BLIP VQA on a given image + text question."""
    img = load_image_from_any(image)
    inputs = processor(img, question, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens)
    answer = processor.decode(out[0], skip_special_tokens=True)
    return answer


def nav_assistant(image, instruction: str):
    """
    Navigation reasoning layer on top of BLIP VQA.

    Returns:
        scene_type (str)
        qa_pairs: list[(question, answer)]
        guidance: main summary string
        steps: list[str] step-by-step instructions
    """
    qa_pairs = []

    # 1) Basic scene understanding
    scene_q = "Is this scene indoors or outdoors?"
    scene_a = answer_question_on_image(image, scene_q)
    qa_pairs.append((scene_q, scene_a))

    instr_lower = instruction.lower()

    # simple YES/NO helpers
    def is_yes(ans: str) -> bool:
        al = ans.lower()
        return any(w in al for w in ["yes", "yeah", "yep", "there is", "visible"])

    def is_no(ans: str) -> bool:
        al = ans.lower()
        return any(w in al for w in ["no", "none", "not visible", "can't see"])

    
    if "exit" in instr_lower or "door" in instr_lower:
        q1 = "Is there a door or exit visible in this image?"
        a1 = answer_question_on_image(image, q1)
        qa_pairs.append((q1, a1))

        if is_no(a1):
            q_path = "Is there a clear path, road, or walkway visible in this image?"
            a_path = answer_question_on_image(image, q_path)
            qa_pairs.append((q_path, a_path))

            guidance = "I do not clearly see a door or exit in this image. "
            steps = []

            if is_yes(a_path):
                q_dir = "Does the path mainly go straight, to the left, or to the right?"
                a_dir = answer_question_on_image(image, q_dir)
                qa_pairs.append((q_dir, a_dir))

                ad = a_dir.lower()
                guidance += "It appears to be a path or corridor. "
                if "right" in ad:
                    guidance += "Follow it as it curves toward the right."
                    steps = [
                        "Start walking straight ahead along the path.",
                        "When the path curves, stay on it as it turns to the right.",
                        "Reassess the scene once the curve ends."
                    ]
                elif "left" in ad:
                    guidance += "Follow it as it curves toward the left."
                    steps = [
                        "Start walking straight ahead along the path.",
                        "When the path curves, stay on it as it turns to the left.",
                        "Stop and reassess at the end of the curve."
                    ]
                elif "straight" in ad or "forward" in ad:
                    guidance += "Continue straight along the visible path."
                    steps = [
                        "Walk straight along the path in front of you.",
                        "Maintain your direction until you reach a junction or the path ends.",
                        "At that point, reassess your surroundings for an exit."
                    ]
                else:
                    guidance += "Continue along the clearest open walkway."
                    steps = [
                        "Move along the most clearly visible walkway.",
                        "Avoid stepping into areas that look blocked or cluttered.",
                        "Pause and reassess when the walkway changes direction."
                    ]
            else:
                guidance += "Move carefully toward the most open, unobstructed area."
                steps = [
                    "Identify the most open area ahead of you.",
                    "Take small steps toward that open area.",
                    "Stop and reassess frequently to avoid obstacles."
                ]

            return scene_a, qa_pairs, guidance, steps

        q_left = "Is the door mainly on the left side of the image? Answer yes or no."
        a_left = answer_question_on_image(image, q_left)
        qa_pairs.append((q_left, a_left))

        q_right = "Is the door mainly on the right side of the image? Answer yes or no."
        a_right = answer_question_on_image(image, q_right)
        qa_pairs.append((q_right, a_right))

        left_yes = is_yes(a_left) and not is_yes(a_right)
        right_yes = is_yes(a_right) and not is_yes(a_left)

        guidance = "I can see an exit-like door in the scene. "
        steps = []

        if left_yes:
            guidance += "Move forward and then towards the left side where the door is visible."
            steps = [
                "Walk straight ahead while keeping the door in view.",
                "Gradually move towards the left side of the room.",
                "Continue until you are directly in front of the door."
            ]
        elif right_yes:
            guidance += "Move forward and then towards the right side where the door is visible."
            steps = [
                "Walk straight ahead while keeping the door in view.",
                "Gradually move towards the right side of the room.",
                "Continue until you reach the door."
            ]
        else:
            guidance += "Move forward toward the side of the scene where the door is most clearly visible."
            steps = [
                "Identify the side (left or right) where the door looks clearest.",
                "Walk forward while keeping that side in your field of view.",
                "Approach the door until you are directly in front of it."
            ]

        return scene_a, qa_pairs, guidance, steps

    if "stairs" in instr_lower or "staircase" in instr_lower:
        q1 = "Is there a staircase visible in this image?"
        a1 = answer_question_on_image(image, q1)
        qa_pairs.append((q1, a1))

        steps = []

        if is_no(a1):
            q_path = "Is there a clear path or corridor visible in this image?"
            a_path = answer_question_on_image(image, q_path)
            qa_pairs.append((q_path, a_path))

            guidance = "I do not clearly see any staircase in this image. "
            if is_yes(a_path):
                guidance += "Follow the main visible path or corridor ahead."
                steps = [
                    "Walk along the main corridor or path in front of you.",
                    "Keep an eye out for any stairs or level changes along the way.",
                    "Stop and reassess when you reach a junction or doorway."
                ]
            else:
                guidance += "Move carefully toward the clearest open space you can see."
                steps = [
                    "Choose the most open area in your field of view.",
                    "Take small steps toward it while avoiding obstacles.",
                    "Look for stairs from that new position."
                ]
            return scene_a, qa_pairs, guidance, steps

        q2 = "Are the stairs in front, to the left, or to the right?"
        a2 = answer_question_on_image(image, q2)
        qa_pairs.append((q2, a2))

        guidance = "I can identify stairs in the scene. "
        al = a2.lower()

        if "left" in al:
            guidance += "Move forward and then towards the left side to reach the staircase."
            steps = [
                "Walk straight ahead while keeping the stairs in sight.",
                "Angle your movement towards the left side.",
                "Stop when you are directly at the base of the stairs."
            ]
        elif "right" in al:
            guidance += "Move forward and then towards the right side to reach the staircase."
            steps = [
                "Walk straight ahead while watching the stairs.",
                "Angle your movement towards the right side.",
                "Stop when you are at the base of the stairs."
            ]
        else:
            guidance += "Move straight ahead towards the staircase."
            steps = [
                "Walk straight towards the stairs in front of you.",
                "Slow down as you get close to the first step.",
                "Stop just before starting to climb the stairs."
            ]

        return scene_a, qa_pairs, guidance, steps


    q1 = "Is there a clear path, road, or walkway visible in this image?"
    a1 = answer_question_on_image(image, q1)
    qa_pairs.append((q1, a1))

    steps = []

    if is_yes(a1):
        q2 = "Does the path mainly go straight, to the left, or to the right?"
        a2 = answer_question_on_image(image, q2)
        qa_pairs.append((q2, a2))

        guidance = "From this viewpoint, "
        al = a2.lower()
        if "straight" in al or "forward" in al:
            guidance += "you can move straight ahead along the visible path."
            steps = [
                "Face the direction of the path in front of you.",
                "Walk straight along the path.",
                "Continue until the path curves or you reach a junction, then reassess."
            ]
        elif "left" in al:
            guidance += "you should move towards the left along the path."
            steps = [
                "Walk a short distance forward.",
                "When the path splits, follow the branch going left.",
                "Stay on the left branch until you reach a new landmark or junction."
            ]
        elif "right" in al:
            guidance += "you should move towards the right along the path."
            steps = [
                "Walk a short distance forward.",
                "When the path splits, follow the branch going right.",
                "Stay on the right branch until the scene changes or you reach the goal."
            ]
        else:
            guidance += "follow the main path or walkway visible in front of you."
            steps = [
                "Proceed along the most clearly visible walkway.",
                "Avoid moving into cluttered or blocked areas.",
                "Stop and reassess when the path becomes unclear."
            ]
    else:
        guidance = (
            "I do not see a distinct path or road in this image. "
            "You should move carefully towards the most open, unobstructed area."
        )
        steps = (
            "Look for the largest open space in front of you.",
            "Take small, careful steps towards that area.",
            "Stop frequently to check for obstacles and reassess your direction."
        )

    return scene_a, qa_pairs, guidance, steps


st.sidebar.title("Vision-Language Navigation Assistant")
st.sidebar.markdown(
    """
Upload an image and provide a navigation-style instruction, e.g.:

- "Guide me towards the exit."
- "Where should I move to continue along the road?"
- "How do I reach the stairs?"

The app uses a BLIP VQA model to understand the scene
and generate navigation guidance with step-by-step instructions.
"""
)

st.title("Vision Language Navigation Assistant")

tab1, tab2 = st.tabs(["Upload Image", "Image URL"])
uploaded_img = None

with tab1:
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if file is not None:
        uploaded_img = Image.open(file).convert("RGB")

with tab2:
    url = st.text_input("Or paste an image URL")
    if url:
        try:
            uploaded_img = load_image_from_any(url)
        except Exception as e:
            st.error(f"Could not load image from URL: {e}")

if uploaded_img is not None:
    st.image(uploaded_img, caption="Input Image", use_column_width=True)

instruction = st.text_input("Instruction / Question", value="Guide me towards the exit.")

run_button = st.button("Run Navigation Assistant")

if run_button:
    if uploaded_img is None:
        st.warning("Please upload an image or provide a valid image URL.")
    elif not instruction.strip():
        st.warning("Please enter an instruction.")
    else:
        with st.spinner("Thinking about the scene..."):
            start_time = time.time()
            scene_type, qa_pairs, guidance, steps = nav_assistant(uploaded_img, instruction)
            elapsed = time.time() - start_time

        st.markdown("### 🧠 Scene Understanding")
        st.write(f"Scene type (model's guess): **{scene_type}**")

        st.markdown("### 🔍 Model Q&A Steps")
        for q, a in qa_pairs:
            st.write(f"**Q:** {q}")
            st.write(f"**A:** {a}")
            st.write("---")

        st.markdown("### 🧭 High-level Guidance")
        st.success(guidance)

        if steps:
            st.markdown("### 🪜 Step-by-step Plan")
            for i, s in enumerate(steps, start=1):
                st.write(f"**Step {i}.** {s}")

        st.caption(f"Inference time: {elapsed:.2f} seconds")
