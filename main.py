"""
Sentiment Analysis Application
A general AI-NLP application for analyzing sentiment in any text type.
"""

import streamlit as st
import pandas as pd
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
import torch


@st.cache_resource
def load_sentiment_model():
    """Load the sentiment analysis model."""
    return pipeline(
        task="text-classification",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        device=-1  # CPU
    )


def analyze_text(text, model):
    """Analyze sentiment of a single text."""
    result = model(text)[0]
    return {
        "text": text,
        "label": result["label"],
        "score": result["score"]
    }


def analyze_batch(texts, model, progress_bar=None):
    """Analyze sentiment of multiple texts."""
    results = []
    for i, text in enumerate(texts):
        result = analyze_text(text, model)
        results.append(result)
        if progress_bar:
            progress_bar.progress((i + 1) / len(texts))
    return results


def get_sentiment_emoji(label):
    """Get emoji for sentiment label."""
    emojis = {
        "POSITIVE": "😊",
        "NEGATIVE": "😞",
        "NEUTRAL": "😐"
    }
    return emojis.get(label.upper(), "❓")


def get_sentiment_color(label):
    """Get color for sentiment label."""
    colors = {
        "POSITIVE": "green",
        "NEGATIVE": "red",
        "NEUTRAL": "gray"
    }
    return colors.get(label.upper(), "gray")


def main():
    st.set_page_config(
        page_title="Sentiment Analyzer",
        page_icon="💭",
        layout="wide"
    )

    st.title("💭 Sentiment Analysis Application")
    st.markdown("Analyze the sentiment of any text using AI-NLP")

    # Sidebar for settings
    st.sidebar.header("Settings")
    text_type = st.sidebar.selectbox(
        "Text Type",
        ["General", "Product Reviews", "Social Media", "Customer Feedback",
         "Email/Message", "Article/Summary", "Custom"]
    )

    text_type_descriptions = {
        "General": "Any type of text input",
        "Product Reviews": "Customer reviews about products",
        "Social Media": "Tweets, posts, comments",
        "Customer Feedback": "Support tickets, feedback forms",
        "Email/Message": "Emails or chat messages",
        "Article/Summary": "Long-form content",
        "Custom": "User-defined text type"
    }

    st.sidebar.info(f"**{text_type}**: {text_type_descriptions[text_type]}")

    # Main content area
    tab1, tab2, tab3 = st.tabs(["📝 Single Text", "📋 Batch Analysis", "ℹ️ About"])

    with tab1:
        col1, col2 = st.columns([2, 1])

        with col1:
            input_text = st.text_area(
                "Enter text to analyze:",
                height=200,
                placeholder="Type or paste your text here..."
            )

        with col2:
            st.markdown("### Quick Examples")
            examples = [
                "This product is amazing! I love it so much.",
                "Terrible experience. Would not recommend to anyone.",
                "The service was okay, nothing special."
            ]
            for i, ex in enumerate(examples):
                if st.button(f"Example {i+1}", key=f"ex_{i}"):
                    input_text = ex

        if st.button("Analyze Sentiment", type="primary"):
            if input_text.strip():
                with st.spinner("Analyzing sentiment..."):
                    model = load_sentiment_model()
                    result = analyze_text(input_text, model)

                    st.markdown("### Results")
                    col1, col2 = st.columns(2)

                    with col1:
                        emoji = get_sentiment_emoji(result["label"])
                        color = get_sentiment_color(result["label"])
                        st.markdown(
                            f"<h2 style='color: {color}; text-align: center;'>"
                            f"{emoji} {result['label']}</h2>",
                            unsafe_allow_html=True
                        )

                    with col2:
                        score = result["score"]
                        st.metric("Confidence Score", f"{score:.2%}")

                    # Progress bar for confidence
                    st.progress(score)

                    # Interpretation
                    st.markdown("### Interpretation")
                    if result["label"] == "POSITIVE":
                        if score > 0.9:
                            st.success("Strong positive sentiment detected!")
                        elif score > 0.7:
                            st.success("Moderate positive sentiment detected.")
                        else:
                            st.info("Weak positive sentiment detected.")
                    elif result["label"] == "NEGATIVE":
                        if score > 0.9:
                            st.error("Strong negative sentiment detected!")
                        elif score > 0.7:
                            st.error("Moderate negative sentiment detected.")
                        else:
                            st.info("Weak negative sentiment detected.")
                    else:
                        st.info("Neutral sentiment detected.")
            else:
                st.warning("Please enter some text to analyze.")

    with tab2:
        st.markdown("### Batch Text Analysis")
        st.markdown("Upload a CSV file or enter multiple texts (one per line)")

        batch_method = st.radio(
            "Input Method",
            ["Text Input (one per line)", "CSV Upload"],
            horizontal=True
        )

        if batch_method == "Text Input (one per line)":
            batch_text = st.text_area(
                "Enter texts (one per line):",
                height=200,
                placeholder="Text 1\nText 2\nText 3"
            )

            if st.button("Analyze Batch", type="primary"):
                if batch_text.strip():
                    texts = [t.strip() for t in batch_text.split("\n") if t.strip()]

                    if texts:
                        with st.spinner(f"Analyzing {len(texts)} texts..."):
                            model = load_sentiment_model()
                            progress_bar = st.progress(0)
                            results = analyze_batch(texts, model, progress_bar)

                        # Display results
                        st.markdown("### Batch Results")

                        df = pd.DataFrame(results)
                        df["score_formatted"] = df["score"].apply(lambda x: f"{x:.2%}")
                        df["emoji"] = df["label"].apply(get_sentiment_emoji)

                        # Summary
                        col1, col2, col3 = st.columns(3)
                        positive_count = sum(1 for r in results if r["label"] == "POSITIVE")
                        negative_count = sum(1 for r in results if r["label"] == "NEGATIVE")
                        neutral_count = sum(1 for r in results if r["label"] == "NEUTRAL")

                        col1.metric("Positive", positive_count)
                        col2.metric("Negative", negative_count)
                        col3.metric("Neutral", neutral_count)

                        # Results table
                        st.dataframe(
                            df[["emoji", "text", "label", "score_formatted"]],
                            use_container_width=True,
                            height=300
                        )
                else:
                    st.warning("Please enter some texts to analyze.")

        else:
            uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

            if uploaded_file:
                df = pd.read_csv(uploaded_file)
                st.write("Preview:", df.head())

                text_column = st.selectbox("Select text column:", df.columns)

                if st.button("Analyze CSV", type="primary"):
                    texts = df[text_column].dropna().tolist()

                    if texts:
                        with st.spinner(f"Analyzing {len(texts)} texts..."):
                            model = load_sentiment_model()
                            progress_bar = st.progress(0)
                            results = analyze_batch(texts, model, progress_bar)

                        # Add results to dataframe
                        df["sentiment"] = [r["label"] for r in results]
                        df["confidence"] = [r["score"] for r in results]

                        # Summary
                        st.markdown("### Results Summary")
                        col1, col2, col3 = st.columns(3)
                        positive_count = sum(1 for r in results if r["label"] == "POSITIVE")
                        negative_count = sum(1 for r in results if r["label"] == "NEGATIVE")
                        neutral_count = sum(1 for r in results if r["label"] == "NEUTRAL")

                        col1.metric("Positive", positive_count)
                        col2.metric("Negative", negative_count)
                        col3.metric("Neutral", neutral_count)

                        # Download results
                        csv = df.to_csv(index=False)
                        st.download_button(
                            "Download Results",
                            csv,
                            "sentiment_results.csv",
                            "text/csv"
                        )

    with tab3:
        st.markdown("### About This Application")
        st.markdown("""
        **Sentiment Analysis Application** uses advanced NLP to analyze the sentiment
        of any text input.

        **Features:**
        - Single text analysis
        - Batch processing for multiple texts
        - CSV file upload support
        - Confidence scores
        - Support for various text types

        **Model:** DistilBERT fine-tuned on SST-2 (Stanford Sentiment Treebank)

        **Supported Sentiments:**
        - 😊 Positive
        - 😞 Negative
        - 😐 Neutral
        """)

        st.markdown("---")
        st.markdown("Built with Streamlit and Transformers")


if __name__ == "__main__":
    main()