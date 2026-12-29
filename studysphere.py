import streamlit as st
import fitz
import nltk
import re
import random

from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="StudySphere | AI Study Assistant",
    page_icon="📚",
    layout="wide"
)



# --------------------------------
# CUSTOM DESIGN
# --------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F5F6FC !important;
}

/* General text */
.stApp p,
.stApp label,
.stApp li,
.stApp [data-testid="stMarkdownContainer"] {
    color: #29265B;
}

/* Headings */
h1, h2, h3, h4 {
    color: #29265B !important;
    font-weight: 700 !important;
}

/* Main title */
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #29265B !important;
}

/* Subtitle */
.subtitle {
    font-size: 17px;
    color: #666681 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #EAE9FA !important;
}

section[data-testid="stSidebar"] * {
    color: #29265B !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: white !important;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E2E0F5;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetricValue"] {
    color: #29265B !important;
}

/* Buttons */
.stButton button,
.stDownloadButton button {
    background-color: #6259D9 !important;
    color: white !important;
    border: none !important;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background-color: #4840AE !important;
    color: white !important;
}

/* Text areas and text inputs */
.stTextArea textarea,
.stTextInput input {
    background-color: white !important;
    color: #29265B !important;
    border: 1px solid #D5D2EF !important;
    border-radius: 8px;
}

/* Select box */
.stSelectbox div[data-baseweb="select"] {
    background-color: white !important;
    color: #29265B !important;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: white !important;
    border: 1px dashed #AAA4E5 !important;
    border-radius: 12px;
    padding: 15px;
}

div[data-testid="stFileUploader"] section {
    background-color: white !important;
    border: none !important;
}

div[data-testid="stFileUploader"] section * {
    color: #29265B !important;
}

div[data-testid="stFileUploader"] button {
    background-color: #6259D9 !important;
    color: white !important;
    border: none !important;
}

/* Get Started message */
div[data-testid="stAlert"] {
    background-color: #EAE9FA !important;
    border: 1px solid #D5D2EF !important;
    border-radius: 10px;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #29265B !important;
}

div[data-testid="stAlert"] svg {
    color: #6259D9 !important;
}

/* Expanders */
div[data-testid="stExpander"] {
    background-color: white !important;
    border: 1px solid #E2E0F5;
    border-radius: 10px;
}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary * {
    color: #29265B !important;
}

/* Radio buttons and checkboxes */
.stRadio label,
.stCheckbox label {
    color: #29265B !important;
}

/* Success, warning and error messages */
div[data-testid="stAlert"] p {
    color: #29265B !important;
}

/* Divider */
hr {
    border-color: #D5D2EF !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# SIDEBAR NAVIGATION
# --------------------------------

st.sidebar.title("StudySphere")
st.sidebar.caption("SMART LEARNING PLATFORM")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Smart Summary",
        "Key Concepts",
        "Quiz Generator",
        "Flashcards"
    ]
)

# --------------------------------
# SESSION STATE
# --------------------------------

if "study_text" not in st.session_state:
    st.session_state.study_text = ""

if "summary" not in st.session_state:
    st.session_state.summary = ""

if "keywords" not in st.session_state:
    st.session_state.keywords = []

if "quiz" not in st.session_state:
    st.session_state.quiz = []

if "flashcards" not in st.session_state:
    st.session_state.flashcards = []


# --------------------------------
# TEXT EXTRACTION
# --------------------------------

def extract_pdf_text(uploaded_file):

    document = fitz.open(
        stream=uploaded_file.read(),
        filetype="pdf"
    )

    text = ""

    for page in document:
        text += page.get_text()

    return text


# --------------------------------
# SUMMARIZER
# --------------------------------

def generate_summary(text, summary_length="Medium"):

    sentences = sent_tokenize(text)

    if len(sentences) <= 2:
        return text

    sizes = {
        "Short": 2,
        "Medium": 4,
        "Detailed": 6
    }

    count = min(sizes[summary_length], len(sentences))

    vectorizer = TfidfVectorizer(stop_words="english")

    matrix = vectorizer.fit_transform(sentences)

    scores = matrix.sum(axis=1)

    scores = [float(scores[i, 0]) for i in range(len(sentences))]

    ranked = sorted(
        enumerate(scores),
        key=lambda x: x[1],
        reverse=True
    )

    selected = sorted(
        [index for index, score in ranked[:count]]
    )

    return " ".join(sentences[i] for i in selected)


# --------------------------------
# KEYWORD EXTRACTION
# --------------------------------

def extract_keywords(text, top_n=10):

    sentences = sent_tokenize(text)

    if not sentences:
        return []

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=1000
    )

    matrix = vectorizer.fit_transform(sentences)

    scores = matrix.mean(axis=0).A1

    keywords = sorted(
        zip(vectorizer.get_feature_names_out(), scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [word for word, score in keywords[:top_n]]


# --------------------------------
# QUIZ GENERATOR
# --------------------------------

def generate_quiz(text, num_questions=5):

    sentences = sent_tokenize(text)
    keywords = extract_keywords(text, top_n=30)

    quiz = []

    for sentence in sentences:

        for keyword in keywords:

            if len(keyword.split()) != 1:
                continue

            if keyword.lower() in sentence.lower():

                wrong = [
                    word for word in keywords
                    if word.lower() != keyword.lower()
                    and len(word.split()) == 1
                ]

                if len(wrong) < 3:
                    continue

                question = re.sub(
                    re.escape(keyword),
                    "________",
                    sentence,
                    flags=re.IGNORECASE
                )

                options = random.sample(wrong, 3)
                options.append(keyword)
                random.shuffle(options)

                quiz.append({
                    "question": question,
                    "options": options,
                    "answer": keyword
                })

                break

        if len(quiz) >= num_questions:
            break

    return quiz


# --------------------------------
# FLASHCARD GENERATOR
# --------------------------------

def generate_flashcards(text, num_cards=8):

    sentences = sent_tokenize(text)
    keywords = extract_keywords(text, top_n=30)

    cards = []

    for keyword in keywords:

        for sentence in sentences:

            if keyword.lower() in sentence.lower():

                cards.append({
                    "question": f"What is {keyword}?",
                    "answer": sentence
                })

                break

        if len(cards) >= num_cards:
            break

    return cards


# --------------------------------
# DASHBOARD
# --------------------------------

if page == "Dashboard":

    st.subheader("Welcome to your study space! 👋")

    st.write(
        "Transform your lecture notes into summaries, "
        "quizzes, concepts and flashcards."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Study Material", "PDF / Text")
    col2.metric("NLP Features", "4")
    col3.metric("Learning Mode", "Smart")

    st.markdown("### Get Started")

    st.info(
        "Upload your lecture notes using the panel below "
        "to begin your learning journey."
    )


# --------------------------------
# UPLOAD PANEL
# --------------------------------

if page == "Dashboard":

    st.subheader("Upload Study Material")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if uploaded_file:

        try:
            extracted_text = extract_pdf_text(uploaded_file)

            if extracted_text.strip():

                st.session_state.study_text = extracted_text

                st.success("Your study material was uploaded successfully!")

                st.write(
                    "Extracted words:",
                    len(extracted_text.split())
                )

            else:
                st.warning(
                    "No readable text found in this PDF."
                )

        except Exception as error:
            st.error(f"PDF reading error: {error}")

    pasted_text = st.text_area(
        "Or paste your lecture notes here",
        height=150
    )

    if st.button("Use Pasted Text"):

        if pasted_text.strip():

            st.session_state.study_text = pasted_text

            st.success("Your study material is ready!")

        else:
            st.warning("Please enter some text first.")


# --------------------------------
# SMART SUMMARY
# --------------------------------

elif page == "Smart Summary":

    st.subheader("📝 Smart Summary")

    length = st.selectbox(
        "Choose summary length",
        ["Short", "Medium", "Detailed"]
    )

    if st.button("Generate Summary"):

        if st.session_state.study_text.strip():

            try:

                st.session_state.summary = generate_summary(
                    st.session_state.study_text,
                    length
                )

            except ValueError:
                st.error(
                    "Not enough readable text to generate a summary."
                )

        else:
            st.warning("Upload or paste study material on the Dashboard first.")

    if st.session_state.summary:

        st.markdown("### Your Summary")

        st.write(st.session_state.summary)

        st.download_button(
            "Download Summary",
            st.session_state.summary,
            file_name="StudySphere_Summary.txt"
        )


# --------------------------------
# KEY CONCEPTS
# --------------------------------

elif page == "Key Concepts":

    st.subheader("🔑 Key Concepts")

    if st.button("Extract Key Concepts"):

        if st.session_state.study_text.strip():

            try:

                st.session_state.keywords = extract_keywords(
                    st.session_state.study_text,
                    top_n=12
                )

            except ValueError:
                st.error("Not enough text to extract concepts.")

        else:
            st.warning("Upload or paste study material first.")

    if st.session_state.keywords:

        for index, keyword in enumerate(
            st.session_state.keywords,
            start=1
        ):

            st.markdown(f"**{index}. {keyword.title()}**")


# --------------------------------
# QUIZ GENERATOR
# --------------------------------

elif page == "Quiz Generator":

    st.subheader("🎯 Practice Quiz")

    if st.button("Generate Quiz"):

        if st.session_state.study_text.strip():

            st.session_state.quiz = generate_quiz(
                st.session_state.study_text,
                5
            )

        else:
            st.warning("Upload or paste study material first.")

    if st.session_state.quiz:

        with st.form("quiz_form"):

            answers = []

            for index, question in enumerate(
                st.session_state.quiz
            ):

                st.write(
                    f"**Q{index + 1}. {question['question']}**"
                )

                answer = st.radio(
                    "Select an answer:",
                    question["options"],
                    key=f"quiz_{index}"
                )

                answers.append(answer)

            submitted = st.form_submit_button("Submit Quiz")

            if submitted:

                score = 0

                for answer, question in zip(
                    answers,
                    st.session_state.quiz
                ):

                    if answer.lower() == question["answer"].lower():
                        score += 1

                st.success(
                    f"Your Score: {score}/{len(st.session_state.quiz)}"
                )


# --------------------------------
# FLASHCARDS
# --------------------------------

elif page == "Flashcards":

    st.subheader("🗂️ Revision Flashcards")

    if st.button("Create Flashcards"):

        if st.session_state.study_text.strip():

            st.session_state.flashcards = generate_flashcards(
                st.session_state.study_text,
                8
            )

        else:
            st.warning("Upload or paste study material first.")

    if st.session_state.flashcards:

        for index, card in enumerate(
            st.session_state.flashcards
        ):

            with st.expander(
                f"Flashcard {index + 1}: {card['question']}"
            ):

                st.write(card["answer"])


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "StudySphere | AI-Powered Student Learning Assistant"
)
