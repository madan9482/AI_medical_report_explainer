"""
Medical Report Explainer - Main Streamlit Application
A comprehensive tool for explaining medical reports using RAG and LLM
"""

import streamlit as st
import uuid
from pathlib import Path
import pandas as pd
import time

# Configure page
st.set_page_config(
    page_title="🏥 Medical Report Explainer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import our modules
from config.config import (
    PAGE_TITLE, DISCLAIMER, READING_LEVELS, MISTRAL_API_KEY
)
from src.document_processor import DocumentProcessor, create_sample_medical_text
from src.embeddings import initialize_embeddings_system
from src.llm_integration import MedicalExplainer, create_medical_disclaimer
from src.data_ingestion import create_medical_corpus
from utils.feedback import render_feedback_widget, display_feedback_dashboard


def inject_custom_css():
    """Inject creative visual style into Streamlit app"""
    st.markdown(
        """
        <style>
        body {
            background-color: #eaf3f8;
            background-image:
                radial-gradient(circle at 20% 20%, rgba(255, 255, 255, 0.85) 0%, rgba(255, 255, 255, 0) 40%),
                radial-gradient(circle at 80% 30%, rgba(230, 249, 255, 0.75) 0%, rgba(230, 249, 255, 0) 35%),
                linear-gradient(135deg, #f1f9ff 0%, #e7f5ff 45%, #dff0f9 100%);
            background-attachment: fixed;
            background-repeat: no-repeat;
            background-size: cover;
            color: #163d64;
        }
        .stApp {
            background: rgba(255, 255, 255, 0.68);
            backdrop-filter: blur(8px);
        }
        .css-1d391kg, .css-1vn8d7x, .css-1wr0rq6 {
            /* generic streamlit container selector fallbacks for sidebars + main panels */
            background: rgba(255, 255, 255, 0.96);
        }
        .stSidebar {
            background: linear-gradient(180deg, #f7fcff 0%, #d8efff 100%);
            border-right: 1px solid rgba(0, 102, 153, 0.15);
        }
        .card {
            border: 1px solid rgba(29, 131, 241, 0.3);
            border-radius: 14px;
            padding: 1rem;
            margin-bottom: 1rem;
            background-color: rgba(255, 255, 255, 0.95);
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.08);
        }
        .card::before {
            content: '⚕️';
            margin-right: 0.35rem;
        }
        .section-card h4, .term-card h4, .summary-card h4, .chat-user, .chat-bot {
            margin: 0 0 0.7rem 0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .term-card {
            border: 1px solid rgba(255, 99, 93, 0.25);
            border-radius: 10px;
            padding: 0.75rem;
            background: linear-gradient(160deg, rgba(255, 246, 239, 0.9), rgba(255, 230, 227, 0.9));
        }
        .summary-card {
            border: 1px solid rgba(44, 160, 44, 0.3);
            border-radius: 12px;
            padding: 1rem;
            background: rgba(237, 249, 245, 0.95);
            margin-top: 0.7rem;
        }
        .chat-user {
            background: rgba(66, 133, 244, 0.12);
            border-left: 4px solid rgba(66, 133, 244, 0.8);
            padding: 0.75rem;
            border-radius: 6px;
        }
        .chat-bot {
            background: rgba(85, 139, 47, 0.12);
            border-left: 4px solid rgba(85, 139, 47, 0.8);
            padding: 0.75rem;
            border-radius: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def rerun_if_supported():
    """Rerun the Streamlit script if supported by this Streamlit release."""
    if hasattr(st, "experimental_rerun"):
        st.experimental_rerun()


def initialize_session_state():
    """Initialize session state variables"""
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    
    if "medical_text" not in st.session_state:
        st.session_state.medical_text = ""
    
    if "extracted_sections" not in st.session_state:
        st.session_state.extracted_sections = {}
    
    if "complex_terms" not in st.session_state:
        st.session_state.complex_terms = []
    
    if "embeddings_initialized" not in st.session_state:
        st.session_state.embeddings_initialized = False

    # Dashboard metrics
    if "reports_processed" not in st.session_state:
        st.session_state.reports_processed = 0
    if "summaries_generated" not in st.session_state:
        st.session_state.summaries_generated = 0
    if "questions_answered" not in st.session_state:
        st.session_state.questions_answered = 0
    if "terms_explained" not in st.session_state:
        st.session_state.terms_explained = 0
    if "api_response_times" not in st.session_state:
        st.session_state.api_response_times = []
    if "selected_question" not in st.session_state:
        st.session_state.selected_question = ""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def render_sidebar():
    """Render sidebar with settings and information"""
    with st.sidebar:
        st.title("🏥 Medical Report Explainer")
        
        # API Key status
        if MISTRAL_API_KEY:
            st.success("✅ MISTRAL_API_KEY configured")
        else:
            st.error("❌ MISTRAL_API_KEY not set")
            st.info("Set MISTRAL_API_KEY environment variable")
        
        st.markdown("---")
        
        # Reading level selection
        st.subheader("⚙️ Settings")
        reading_level = st.selectbox(
            "Select Reading Level:",
            options=list(READING_LEVELS.keys()),
            index=1,  # Default to "8th-grade"
            help="Choose how complex the explanations should be"
        )
        
        # Enable tooltips
        enable_tooltips = st.checkbox(
            "Enable term tooltips",
            value=True,
            help="Show simple explanations when hovering over complex terms"
        )
        
        # Features toggle
        st.subheader("🔧 Features")
        show_sections = st.checkbox("Show report sections", value=True)
        show_complex_terms = st.checkbox("Highlight complex terms", value=True)
        
        st.markdown("---")
        
        # System status
        st.subheader("📊 System Status")
        
        # Check embeddings system
        if not st.session_state.embeddings_initialized:
            with st.spinner("Checking embeddings system..."):
                success, message = initialize_embeddings_system()
                st.session_state.embeddings_initialized = success
                if success:
                    st.success("✅ Vector store ready")
                else:
                    st.warning("⚠️ Vector store not ready")
                    st.info(message)
        else:
            st.success("✅ Vector store ready")
        
        # Data management
        st.subheader("🗃️ Data Management")
        if st.button("Download Medical Corpus"):
            with st.spinner("Downloading medical corpus..."):
                try:
                    corpus = create_medical_corpus()
                    st.success(f"Downloaded {corpus['total_articles']} articles")
                    # Reinitialize embeddings
                    st.session_state.embeddings_initialized = False
                except Exception as e:
                    st.error(f"Error downloading corpus: {e}")
        
        # Information
        st.markdown("---")
        st.subheader("ℹ️ About")
        st.info("""
        This tool helps explain medical reports in simple language.
        
        **Features:**
        - Upload PDF/TXT/DOCX files
        - Get explanations at different reading levels
        - Ask questions about medical terms
        - Generate summaries
        
        **Data Sources:**
        - PubMed medical literature
        - Mayo Clinic articles
        """)
        
        return reading_level, enable_tooltips, show_sections, show_complex_terms


def render_file_upload():
    """Render file upload section"""
    st.header("📄 Upload Medical Report")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Choose a medical report file",
            type=["pdf", "txt", "docx"],
            help="Upload a PDF, TXT, or DOCX file containing a medical report"
        )
        
        if uploaded_file is not None:
            # Process the uploaded file
            processor = DocumentProcessor()
            
            with st.spinner("Extracting text from file..."):
                result = processor.extract_text(uploaded_file)
            
            if result["success"]:
                st.success(f"✅ Text extracted successfully!")
                st.session_state.reports_processed += 1
                
                # Show file info - handle metadata safely
                metadata = result.get("metadata", {})
                if metadata and 'name' in metadata and 'size' in metadata:
                    st.info(f"📁 {metadata['name']} ({metadata['size']:,} bytes)")
                else:
                    st.info(f"📁 {uploaded_file.name} ({getattr(uploaded_file, 'size', 0):,} bytes)")
                
                # Store extracted text
                extracted_text = result.get("text", "")
                if extracted_text:
                    st.session_state.medical_text = processor.preprocess_medical_text(extracted_text)
                    
                    # Extract sections
                    st.session_state.extracted_sections = processor.extract_medical_sections(
                        st.session_state.medical_text
                    )
                    
                    # Preview text
                    with st.expander("📖 Preview extracted text"):
                        preview_text = st.session_state.medical_text
                        if len(preview_text) > 1000:
                            preview_text = preview_text[:1000] + "..."
                        
                        st.text_area(
                            "Extracted text:",
                            value=preview_text,
                            height=200,
                            disabled=True
                        )
                else:
                    st.warning("⚠️ No text was extracted from the file. Please check if the file contains readable text.")
                    st.session_state.medical_text = ""
                    st.session_state.extracted_sections = {}
            else:
                st.error("❌ Failed to extract text from file")
                errors = result.get("errors", ["Unknown error occurred"])
                for error in errors:
                    st.error(f"Error: {error}")
    
    with col2:
        st.subheader("🧪 Try Sample Report")
        if st.button("Load Sample Medical Report"):
            st.session_state.medical_text = create_sample_medical_text()
            processor = DocumentProcessor()
            st.session_state.extracted_sections = processor.extract_medical_sections(
                st.session_state.medical_text
            )
            st.success("✅ Sample report loaded!")
            st.rerun()


def render_medical_sections(show_sections: bool):
    """Render extracted medical sections"""
    if not show_sections or not st.session_state.extracted_sections:
        return
    
    st.header("📋 Report Sections")
    
    sections = st.session_state.extracted_sections
    
    # Create tabs for different sections
    section_names = [name.replace("_", " ").title() for name in sections.keys() if sections[name].strip()]
    
    if section_names:
        tabs = st.tabs(section_names)
        
        section_keys = [key for key in sections.keys() if sections[key].strip()]
        
        for tab, section_key in zip(tabs, section_keys):
            with tab:
                st.markdown(
                    f"""
                    <div class='card section-card'>
                    <h4>{section_key.replace('_', ' ').title()}</h4>
                    <p style='white-space: pre-wrap; line-height: 1.4; color: #333;'>{sections[section_key]}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_complex_terms(show_complex_terms: bool, enable_tooltips: bool):
    """Render complex terms identification"""
    if not show_complex_terms or not st.session_state.medical_text:
        return
    
    st.header("🔍 Complex Medical Terms")
    
    # Initialize medical explainer
    explainer = MedicalExplainer()
    
    # Identify complex terms
    complex_terms = explainer.identify_complex_terms(st.session_state.medical_text)
    st.session_state.complex_terms = complex_terms
    
    if complex_terms:
        st.subheader("Found complex terms in your report:")
        
        for i, term_info in enumerate(complex_terms):
            st.markdown(
                f"""
                <div class='card term-card'>
                <h4>🏷️ {term_info['term'].title()}</h4>
                <p><strong>Simple explanation:</strong> {term_info['simple_explanation']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button(f"Get detailed explanation for {term_info['term']}", key=f"explain_{i}"):
                reading_level = st.session_state.get("reading_level", "8th-grade")
                start = time.time()
                with st.spinner("Getting detailed explanation..."):
                    explanation = explainer.explain_medical_term(
                        term_info['term'],
                        reading_level=reading_level,
                        context=st.session_state.medical_text[:500]
                    )
                    st.markdown(
                        f"""
                        <div class='card'>
                        <h4>Detailed Explanation for {term_info['term']}</h4>
                        <p style='white-space: pre-wrap; line-height: 1.4; color: #333;'>{explanation}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    
                    # Add feedback widget
                    render_feedback_widget(
                        feedback_type="explanation",
                        query=term_info['term'],
                        response=explanation
                    )

                elapsed = time.time() - start
                st.session_state.api_response_times.append(elapsed)
                st.session_state.terms_explained += 1
    else:
        st.info("No complex terms detected in the uploaded report.")


def render_summary_generation(reading_level: str):
    """Render summary generation section"""
    if not st.session_state.medical_text:
        return
    
    st.header("📝 Generate Summary")
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        if st.button("Generate Summary", type="primary"):
            explainer = MedicalExplainer()
            start = time.time()
            
            with st.spinner("Generating summary..."):
                summary = explainer.generate_summary(
                    st.session_state.medical_text,
                    reading_level=reading_level
                )
                
                # Store in session state
                st.session_state.generated_summary = summary

            elapsed = time.time() - start
            st.session_state.api_response_times.append(elapsed)
            st.session_state.summaries_generated += 1
    
    # Display summary if available
    if hasattr(st.session_state, 'generated_summary'):
        with col1:
            st.subheader(f"Summary ({reading_level} level)")
            st.markdown(
                f"""
                <div class='card summary-card'>
                <p style='white-space: pre-wrap; line-height: 1.5; color: #1c3d5a;'>{st.session_state.generated_summary}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            
            # Add feedback widget
            render_feedback_widget(
                feedback_type="summary",
                query=f"Summary at {reading_level} level",
                response=st.session_state.generated_summary
            )


def render_qa_section(reading_level: str):
    """Render Q&A section"""
    st.header("❓ Ask Questions")

    # Initialize session state defaults
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "question_input" not in st.session_state:
        st.session_state.question_input = ""

    # Example questions for quick interaction
    st.subheader("💭 Example Questions")
    st.caption("Click an example to auto-fill the question input")

    example_questions = [
        "What does this diagnosis mean?",
        "What are the treatment options mentioned?",
        "Should I be worried about these findings?",
        "What do these test results indicate?",
        "What should I ask my doctor about this report?"
    ]

    cols = st.columns(2)
    for i, question in enumerate(example_questions):
        with cols[i % 2]:
            if st.button(f"💬 {question}", key=f"example_q_{i}"):
                st.session_state.question_input = question
                rerun_if_supported()

    # User question input
    user_question = st.text_input(
        "Ask a question about the medical report:",
        value=st.session_state.question_input,
        placeholder="e.g., What does hypertension mean?",
        key="question_input"
    )

    # Action button
    if st.button("Ask Question", type="primary") and user_question.strip():
        explainer = MedicalExplainer()
        start = time.time()

        with st.spinner("Finding answer..."):
            answer = explainer.answer_medical_question(
                question=user_question,
                medical_text=st.session_state.medical_text,
                reading_level=reading_level,
                chat_history=st.session_state.chat_history
            )

        elapsed = time.time() - start
        st.session_state.api_response_times.append(elapsed)
        st.session_state.questions_answered += 1

        st.session_state.chat_history.append({"role": "user", "text": user_question})
        st.session_state.chat_history.append({"role": "assistant", "text": answer})

        # Don't assign to question_input after widget creation; avoid Streamlit API exception.
        # Optionally, to clear text on next run, set default before rendering the widget at top.

    # Show conversation history as chat
    if st.session_state.chat_history:
        st.markdown("---")
        st.subheader("💬 Chat History")
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f"""
                    <div class='chat-user'>
                    <strong>You:</strong> {msg['text']}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class='chat-bot'>
                    <strong>AI:</strong> {msg['text']}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Leave the question input widget only once (key must be unique).


def render_admin_panel():
    """Render admin panel for feedback and system management"""
    st.header("🔧 Admin Panel")
    
    tabs = st.tabs(["Feedback Dashboard", "System Status", "Data Management", "Analytics Dashboard"])

    with tabs[3]:
        render_system_dashboard()  # Add a dedicated analytics panel
    
    with tabs[0]:
        display_feedback_dashboard()
    
    with tabs[1]:
        st.subheader("System Health")
        
        # Check various system components
        col1, col2, col3 = st.columns(3)
        
        with col1:
            active_api = "✅ Active (Mistral)" if MISTRAL_API_KEY else "❌ Inactive"
            st.metric("API Status", active_api)
        
        with col2:
            st.metric("Vector Store", "✅ Ready" if st.session_state.embeddings_initialized else "❌ Not Ready")
        
        with col3:
            # Calculate storage usage
            data_dir = Path("data")
            if data_dir.exists():
                total_size = sum(f.stat().st_size for f in data_dir.rglob('*') if f.is_file())
                st.metric("Storage Used", f"{total_size / (1024*1024):.1f} MB")
            else:
                st.metric("Storage Used", "0 MB")
    
    with tabs[2]:
        st.subheader("Data Operations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Rebuild Vector Store"):
                with st.spinner("Rebuilding vector store..."):
                    success, message = initialize_embeddings_system()
                    if success:
                        st.success("Vector store rebuilt successfully!")
                        st.session_state.embeddings_initialized = True
                    else:
                        st.error(f"Failed to rebuild: {message}")
        
        with col2:
            if st.button("Clear Feedback Data"):
                if st.checkbox("Confirm deletion"):
                    # Clear feedback file
                    from config.config import FEEDBACK_FILE
                    if FEEDBACK_FILE.exists():
                        FEEDBACK_FILE.unlink()
                        st.success("Feedback data cleared!")


def render_system_dashboard():
    """Render interactive analytics/dashboard metrics."""
    st.header("📈 Interactive Project Dashboard")
    st.write("Track usage, API performance, and user interaction metrics in real time.")

    total_api_calls = len(st.session_state.api_response_times)
    avg_response = round(sum(st.session_state.api_response_times) / total_api_calls, 2) if total_api_calls else 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Reports Processed", st.session_state.reports_processed)
    col2.metric("Summaries Generated", st.session_state.summaries_generated)
    col3.metric("Questions Answered", st.session_state.questions_answered)

    col4, col5, col6 = st.columns(3)
    col4.metric("Terms Explained", st.session_state.terms_explained)
    col5.metric("API Calls", total_api_calls)
    col6.metric("Avg Response Time (s)", avg_response)

    if st.session_state.api_response_times:
        st.line_chart(pd.DataFrame({"API Response Time (s)": st.session_state.api_response_times}))

    st.markdown("---")
    st.write("💡 Tip: Interact with the report analyzer, then check this dashboard for real-time changes.")


def main():
    """Main application function"""
    # Initialize session state
    initialize_session_state()

    # Inject creative UI CSS
    inject_custom_css()
    
    # Render sidebar and get settings
    reading_level, enable_tooltips, show_sections, show_complex_terms = render_sidebar()
    st.session_state.reading_level = reading_level
    
    # Main content area
    st.title("🏥 Medical Report Explainer")
    
    # Medical disclaimer
    with st.expander("⚠️ Important Medical Disclaimer - Please Read", expanded=False):
        st.markdown(create_medical_disclaimer())
    
    # Check if we have medical text
    if not st.session_state.medical_text:
        render_file_upload()
    else:
        # Show current report info
        st.success("📄 Medical report loaded and ready for analysis!")
        
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.info(f"📊 Report length: {len(st.session_state.medical_text)} characters")
        with col2:
            if st.button("Load Different Report"):
                # Clear current report
                st.session_state.medical_text = ""
                st.session_state.extracted_sections = {}
                st.session_state.complex_terms = []
                st.rerun()
        with col3:
            if st.button("Download Report Text"):
                st.download_button(
                    label="Download as TXT",
                    data=st.session_state.medical_text,
                    file_name="medical_report.txt",
                    mime="text/plain"
                )
        
        # Main features
        st.markdown("---")
        
        # Render different sections based on settings
        render_medical_sections(show_sections)
        render_complex_terms(show_complex_terms, enable_tooltips)
        render_summary_generation(reading_level)
        render_qa_section(reading_level)
    
    # Admin panel (hidden by default)
    with st.expander("🔧 Admin Panel", expanded=False):
        render_admin_panel()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
    🏥 Medical Report Explainer | Built with Streamlit, LangChain, and GROQ<br>
    For educational purposes only. Always consult healthcare professionals for medical advice.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main() 
