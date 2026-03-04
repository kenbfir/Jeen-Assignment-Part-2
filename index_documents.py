"""
Document Indexing System
=========================

Creates vector embeddings for PDF and DOCX documents and stores them in PostgreSQL.
This module implements document indexing with three chunking strategies:
  - fixed:     Split text into equal-size character chunks with overlap
  - sentence:  Split text at sentence boundaries
  - paragraph: Split text at paragraph boundaries (blank lines / PDF text blocks)

Assignment: Jeen AI Solution - Part 2

Dependencies:
    pip install pymupdf python-docx psycopg2-binary google-genai python-dotenv
"""

import os
import sys
import argparse
import json
from datetime import datetime
import psycopg2
from google import genai
from google.genai import types
from dotenv import load_dotenv
import fitz  # PyMuPDF - used for PDF text extraction with layout awareness

# ============================================================================
# OPTIONAL DEPENDENCIES - DOCX SUPPORT
# ============================================================================
# python-docx is optional; the system will exit gracefully if it's missing
# and a .docx file is provided.
try:
    from docx import Document
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False

# ============================================================================
# CONFIGURATION
# ============================================================================
load_dotenv()  # Load GEMINI_API_KEY and DB_PASSWORD from .env file

# Gemini API Configuration
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')

# Database Configuration
DB_PASSWORD = os.getenv('DB_PASSWORD')
DB_CONFIG = {
    'dbname': 'document_index_db',
    'user': 'postgres',
    'password': DB_PASSWORD,
    'host': 'localhost',
    'port': 5432
}

# Fixed chunking configuration
CHUNK_SIZE = 500    # Max characters per chunk
CHUNK_OVERLAP = 50  # Characters shared between consecutive chunks to preserve context

# ============================================================================
# TEXT EXTRACTION
# ============================================================================

def extract_text_from_pdf(pdf_path):
    """
    Extract text from a PDF file using PyMuPDF's block-level extraction.

    PyMuPDF's "blocks" mode returns individual text blocks as detected by the
    PDF renderer — each block corresponds to a visual paragraph or text region
    on the page. This is more reliable than plain text extraction, which often
    loses paragraph boundaries.

    Each block is a tuple: (x0, y0, x1, y1, text, block_no, block_type)
    We use index [4] to get the text content.

    Args:
        pdf_path (str): Path to the PDF file

    Returns:
        str: Extracted text with paragraphs separated by double newlines,
             ready for paragraph-based chunking
    """
    doc = fitz.open(pdf_path)
    paragraphs = []

    for page in doc:
        blocks = page.get_text("blocks")  # Extract text as layout-aware blocks
        for block in blocks:
            text = block[4].strip()  # block[4] is the text string in the block tuple
            if text:
                paragraphs.append(text)

    # Join blocks with double newline so chunk_text_paragraph can split correctly
    return "\n\n".join(paragraphs)


def extract_text_from_docx(docx_path):
    """
    Extract all text content from a DOCX (Word) file.

    Iterates over each paragraph element in the document and joins them
    with newlines. Empty paragraphs (blank lines in Word) are preserved
    as single newlines, which helps with paragraph detection downstream.

    Args:
        docx_path (str): Path to the DOCX file

    Returns:
        str: Extracted text with paragraphs separated by newlines
    """
    if not DOCX_SUPPORT:
        print("❌ DOCX support not available. Install python-docx:")
        print("   pip install python-docx")
        sys.exit(1)

    try:
        doc = Document(docx_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text.strip()
    except Exception as e:
        print(f"❌ Error extracting text from DOCX: {e}")
        sys.exit(1)


def extract_text_from_file(file_path):
    """
    Route file to the correct extraction function based on file extension.

    Args:
        file_path (str): Path to the file

    Returns:
        str: Extracted plain text from the document
    """
    file_ext = os.path.splitext(file_path)[1].lower()

    if file_ext == '.pdf':
        return extract_text_from_pdf(file_path)
    elif file_ext in ['.docx', '.doc']:
        if file_ext == '.doc':
            print("⚠️  Warning: .doc files not fully supported. Convert to .docx for best results.")
        return extract_text_from_docx(file_path)
    else:
        print(f"❌ Unsupported file type: {file_ext}")
        print("   Supported types: .pdf, .docx")
        sys.exit(1)

# ============================================================================
# TEXT CHUNKING
# ============================================================================

def chunk_text_fixed(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Split text into fixed-size character chunks with overlap.

    Overlap ensures that context is not lost at chunk boundaries —
    the last `overlap` characters of each chunk are repeated at the
    start of the next chunk.

    Args:
        text (str): Input text to chunk
        chunk_size (int): Max number of characters per chunk (default: 500)
        overlap (int): Number of characters to repeat between chunks (default: 50)

    Returns:
        list[str]: List of text chunks
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += (chunk_size - overlap)  # Advance by chunk_size minus overlap

    return chunks


def chunk_text_sentence(text):
    """
    Split text into individual sentence chunks.

    Uses a regex lookbehind to split after sentence-ending punctuation
    (.  !  ?) followed by whitespace, without consuming the whitespace
    as part of the delimiter.

    Args:
        text (str): Input text to chunk

    Returns:
        list[str]: List of sentence strings
    """
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = [s.strip() for s in sentences if s.strip()]
    return chunks


def chunk_text_paragraph(text):
    """
    Split text into paragraph chunks by splitting on double newlines.

    This works in conjunction with extract_text_from_pdf(), which joins
    PyMuPDF text blocks with "\n\n". Each resulting chunk corresponds to
    one visual paragraph from the original document.

    Args:
        text (str): Input text where paragraphs are separated by "\n\n"

    Returns:
        list[str]: List of paragraph strings
    """
    paragraphs = text.split('\n\n')
    chunks = [p.strip() for p in paragraphs if p.strip()]
    return chunks


def chunk_text(text, strategy='fixed'):
    """
    Dispatch to the appropriate chunking function based on strategy name.

    Args:
        text (str): Input text to chunk
        strategy (str): One of 'fixed', 'sentence', or 'paragraph'

    Returns:
        list[str]: List of text chunks
    """
    if strategy == 'fixed':
        return chunk_text_fixed(text)
    elif strategy == 'sentence':
        return chunk_text_sentence(text)
    elif strategy == 'paragraph':
        return chunk_text_paragraph(text)
    else:
        print(f"❌ Unknown chunking strategy: {strategy}")
        sys.exit(1)

# ============================================================================
# EMBEDDING GENERATION
# ============================================================================

def initialize_gemini():
    """
    Initialize and return a Gemini API client using the API key from .env.

    Returns:
        genai.Client: Configured Gemini client
    """
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        return client
    except Exception as e:
        print(f"❌ Error initializing Gemini API: {e}")
        sys.exit(1)


def embed_chunks(chunks, batch_size=100):
    """
    Generate 768-dimensional vector embeddings for a list of text chunks
    using Google's Gemini embedding model.

    Chunks are processed in batches to stay within API limits.
    The RETRIEVAL_DOCUMENT task type optimizes embeddings for semantic search.

    Args:
        chunks (list[str]): Text chunks to embed
        batch_size (int): Number of chunks per API request (default: 100)

    Returns:
        list[list[float]]: List of 768-dimensional embedding vectors,
                           one per input chunk
    """
    try:
        client = initialize_gemini()
        embeddings = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            result = client.models.embed_content(
                model="models/gemini-embedding-001",
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT"  # Optimized for document retrieval
                )
            )

            for embedding_obj in result.embeddings:
                embeddings.append(embedding_obj.values)

            print(f"   Processed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...")

        return embeddings

    except Exception as e:
        print(f"❌ Error generating embeddings: {e}")
        sys.exit(1)

# ============================================================================
# DATABASE OPERATIONS
# ============================================================================

def connect_to_database():
    """
    Establish a connection to the PostgreSQL database using DB_CONFIG.

    Returns:
        psycopg2.connection: Active database connection
    """
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        return conn
    except Exception as e:
        print(f"❌ Error connecting to database: {e}")
        print("   Make sure PostgreSQL is running and credentials in .env are correct.")
        sys.exit(1)


def setup_database(conn):
    """
    Create (or recreate) the document_chunks table in PostgreSQL.

    Drops and recreates the table on each run to ensure a clean schema.
    Embeddings are stored as JSONB (JSON arrays) rather than a native
    vector type, for broad PostgreSQL compatibility.

    Schema:
        id             SERIAL PRIMARY KEY
        chunk_text     TEXT               - The raw text of the chunk
        embedding      JSONB              - The 768-dim embedding as a JSON array
        filename       TEXT               - Source document filename
        split_strategy TEXT               - Chunking strategy used
        created_at     TIMESTAMP          - Insertion timestamp

    Args:
        conn: Active psycopg2 database connection
    """
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS document_chunks;")

    cur.execute("""
        CREATE TABLE document_chunks (
            id SERIAL PRIMARY KEY,
            chunk_text TEXT,
            embedding JSONB,
            filename TEXT,
            split_strategy TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    # Index on filename speeds up filtering by document during retrieval
    cur.execute("CREATE INDEX idx_filename ON document_chunks(filename);")

    conn.commit()
    cur.close()
    print("✅ Database schema ready")


def save_to_database(conn, filename, chunks, embeddings, strategy):
    """
    Insert all chunks and their embeddings into the document_chunks table.

    Args:
        conn: Active psycopg2 database connection
        filename (str): Name of the source document
        chunks (list[str]): Text chunks
        embeddings (list[list[float]]): Corresponding embedding vectors
        strategy (str): Chunking strategy used
    """
    cur = conn.cursor()

    for chunk, embedding in zip(chunks, embeddings):
        cur.execute("""
            INSERT INTO document_chunks (chunk_text, embedding, filename, split_strategy)
            VALUES (%s, %s, %s, %s)
        """, (chunk, json.dumps(embedding), filename, strategy))

    conn.commit()
    cur.close()
    print(f"✅ Saved {len(chunks)} chunks to database")

# ============================================================================
# MAIN WORKFLOW
# ============================================================================

def index_document(file_path, strategy='fixed'):
    """
    Full pipeline to index a document into the vector database.

    Steps:
        1. Validate the file exists
        2. Extract raw text (PDF blocks or DOCX paragraphs)
        3. Chunk text using the selected strategy
        4. Generate Gemini embeddings for each chunk
        5. Store chunks + embeddings in PostgreSQL

    Args:
        file_path (str): Path to the PDF or DOCX file
        strategy (str): Chunking strategy — 'fixed', 'sentence', or 'paragraph'
    """
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        sys.exit(1)

    filename = os.path.basename(file_path)

    print(f"\n📄 Extracting text from: {filename}")
    text = extract_text_from_file(file_path)
    print(f"   Extracted {len(text)} characters.")

    print(f"\n✂️  Chunking using strategy: '{strategy}'")
    chunks = chunk_text(text, strategy)
    print(f"   Created {len(chunks)} chunks.")

    print("\n🔢 Generating embeddings via Gemini API...")
    embeddings = embed_chunks(chunks)

    print("\n💾 Saving to PostgreSQL...")
    conn = connect_to_database()
    setup_database(conn)
    save_to_database(conn, filename, chunks, embeddings, strategy)
    conn.close()

    print(f"\n✨ Successfully indexed '{filename}'")
    print(f"   Strategy:            {strategy}")
    print(f"   Chunks:              {len(chunks)}")
    print(f"   Embedding dimension: {len(embeddings[0]) if embeddings else 0}")

# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    """
    CLI entry point. Parses arguments and kicks off document indexing.

    Usage:
        python index_documents.py <file> [--strategy fixed|sentence|paragraph]
    """
    parser = argparse.ArgumentParser(
        description='Document Indexing System — Index PDFs and DOCX files with vector embeddings',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python index_documents.py document.pdf
  python index_documents.py document.pdf --strategy sentence
  python index_documents.py document.docx --strategy paragraph
        """
    )

    parser.add_argument('file', help='Path to the PDF or DOCX file to index')
    parser.add_argument(
        '--strategy',
        choices=['fixed', 'sentence', 'paragraph'],
        default='fixed',
        help='Chunking strategy (default: fixed)'
    )

    args = parser.parse_args()
    index_document(args.file, args.strategy)


if __name__ == '__main__':
    main()
