import streamlit as st
from src.pipeline import full_relation_extraction_pipeline

st.set_page_config(page_title="Semantic Relation Extraction", layout="wide")

st.title("Semantic Relation Extraction Demo")
st.write("Enter a sentence and extract semantic relations between entities or noun phrases.")

text = st.text_area(
    "Input sentence",
    value="The chef cut the bread with a knife.",
    height=120
)

confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.6, 0.05)

if st.button("Extract Relations"):
    if text.strip():
        results = full_relation_extraction_pipeline(
            text,
            confidence_threshold=confidence_threshold
        )

        if results:
            st.subheader("Extracted Relations")
            st.json(results)

            st.subheader("Readable Output")
            for i, r in enumerate(results, 1):
                st.markdown(f"**Relation {i}**")
                st.write(f"Subject: {r['subject']} ({r['subject_type']})")
                st.write(f"Object: {r['object']} ({r['object_type']})")
                st.write(f"Relation: {r['relation']}")
                st.write(f"Confidence: {r['confidence']}")
                st.write(f"Dependency Score: {r['dep_score']}")
                st.code(r["marked_text"])
        else:
            st.warning("No relation extracted.")
    else:
        st.error("Please enter some text.")