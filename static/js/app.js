/**
 * RAG-Based PDF Chatbot - Interactive Client Application Logic
 */

let currentSessionId = null;
let currentDocuments = [];
let allCitationsMap = {}; // Maps refId to citation metadata for modal inspection

document.addEventListener('DOMContentLoaded', () => {
  initApp();
  setupDragAndDrop();
});

async function initApp() {
  await loadDocuments();
  await loadChatSessions();
}

// --- Navigation Tabs ---
function switchTab(tabId) {
  document.querySelectorAll('.nav-tab').forEach(tab => tab.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));

  const activeBtn = Array.from(document.querySelectorAll('.nav-tab'))
    .find(b => b.getAttribute('onclick') && b.getAttribute('onclick').includes(tabId));
  if (activeBtn) activeBtn.classList.add('active');

  const activeContent = document.getElementById(`tab-${tabId}`);
  if (activeContent) activeContent.classList.add('active');
}

// --- Theme Toggle ---
function toggleTheme() {
  const html = document.documentElement;
  const currentTheme = html.getAttribute('data-theme');
  const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', newTheme);
  
  const btn = document.getElementById('themeToggleBtn');
  btn.innerHTML = newTheme === 'dark' ? '☀️ Light Mode' : '🌙 Dark Mode';
}

// --- Documents Operations ---
async function loadDocuments() {
  try {
    const res = await fetch('/api/v1/documents');
    const json = await res.json();
    if (json.success) {
      currentDocuments = json.data;

      // Update Scope Dropdown
      const select = document.getElementById('docScopeSelect');
      select.innerHTML = '<option value="">🌐 All Uploaded Documents</option>';
      currentDocuments.forEach(doc => {
        const opt = document.createElement('option');
        opt.value = doc.id;
        opt.innerText = `📄 ${doc.filename} (${doc.total_pages} pages)`;
        select.appendChild(opt);
      });

      // Update Document Grid
      const grid = document.getElementById('documentGrid');
      grid.innerHTML = '';

      if (currentDocuments.length === 0) {
        grid.innerHTML = `<p style="color: var(--text-muted); grid-column: 1/-1;">No documents in knowledge base yet. Upload a PDF or click "Seed Demo Knowledge Base".</p>`;
        return;
      }

      currentDocuments.forEach(doc => {
        const card = document.createElement('div');
        card.className = 'glass-card';
        card.style.padding = '1.25rem';
        card.innerHTML = `
          <div style="display: flex; justify-content: space-between; align-items: flex-start;">
            <div style="font-size: 1.8rem; color: var(--primary);">📄</div>
            <button class="btn btn-danger btn-sm" onclick="deleteDocument('${doc.id}')">Delete</button>
          </div>
          <h4 style="margin-top: 0.75rem; color: var(--text-primary); font-size: 0.95rem;">${doc.filename}</h4>
          <p style="font-size: 0.8rem; color: var(--text-muted); margin-top: 0.25rem;">
            ${doc.total_pages} Pages • ${doc.total_chunks} Chunks
          </p>
        `;
        grid.appendChild(card);
      });
    }
  } catch (err) {
    console.error('Error loading documents:', err);
  }
}

async function deleteDocument(docId) {
  if (!confirm('Are you sure you want to delete this document from the knowledge base?')) return;
  await fetch(`/api/v1/documents/${docId}`, { method: 'DELETE' });
  await loadDocuments();
}

// --- Chat Session Operations ---
async function loadChatSessions() {
  try {
    const res = await fetch('/api/v1/chat/sessions');
    const json = await res.json();
    if (json.success) {
      const sessions = json.data;
      const list = document.getElementById('chatSessionsList');
      list.innerHTML = '';

      if (sessions.length > 0 && !currentSessionId) {
        currentSessionId = sessions[0].id;
      }

      sessions.forEach(sess => {
        const item = document.createElement('div');
        item.className = `session-item ${sess.id === currentSessionId ? 'active' : ''}`;
        item.onclick = () => selectSession(sess.id);
        item.innerText = `💬 ${sess.title}`;
        list.appendChild(item);
      });

      if (currentSessionId) {
        await loadSessionMessages(currentSessionId);
      }
    }
  } catch (err) {
    console.error('Error loading chat sessions:', err);
  }
}

async function createNewChatSession() {
  const res = await fetch('/api/v1/chat/sessions', { method: 'POST' });
  const json = await res.json();
  if (json.success) {
    currentSessionId = json.data.id;
    await loadChatSessions();
    document.getElementById('chatMessagesBox').innerHTML = '';
    showWelcomeState();
  }
}

async function selectSession(sessionId) {
  currentSessionId = sessionId;
  await loadChatSessions();
}

async function loadSessionMessages(sessionId) {
  try {
    const res = await fetch(`/api/v1/chat/messages/${sessionId}`);
    const json = await res.json();
    if (json.success) {
      const messages = json.data;
      const container = document.getElementById('chatMessagesBox');
      container.innerHTML = '';

      if (messages.length === 0) {
        showWelcomeState();
        return;
      }

      messages.forEach(msg => {
        appendMessageBubble(msg.role, msg.content, msg.citations);
      });

      container.scrollTop = container.scrollHeight;
    }
  } catch (err) {
    console.error('Error loading session messages:', err);
  }
}

function showWelcomeState() {
  const container = document.getElementById('chatMessagesBox');
  container.innerHTML = `
    <div class="welcome-box" id="welcomeBox">
      <div style="font-size: 3rem; margin-bottom: 0.5rem;">📚</div>
      <h2>Ask Anything About Your PDF Documents</h2>
      <p style="color: var(--text-muted); font-size: 0.9rem; max-width: 500px; margin: 0.5rem auto 1.5rem auto;">
        Upload PDFs to extract knowledge, run vector similarity searches, and receive answers grounded with exact page citations.
      </p>
      
      <div class="suggestion-chips">
        <button class="chip-btn" onclick="sendSuggestedQuestion('What is Retrieval-Augmented Generation (RAG)?')">💡 What is RAG?</button>
        <button class="chip-btn" onclick="sendSuggestedQuestion('How does Cosine Similarity work for vector search?')">📐 How does Cosine Similarity work?</button>
        <button class="chip-btn" onclick="sendSuggestedQuestion('What are the benefits of verifiable source citations?')">📌 Benefits of source citations?</button>
      </div>
    </div>
  `;
}

// --- Send Q&A Query ---
async function handleSendQuery(event) {
  event.preventDefault();
  const input = document.getElementById('queryInput');
  const text = input.value.trim();
  if (!text) return;

  input.value = '';
  await executeQuery(text);
}

function sendSuggestedQuestion(questionText) {
  executeQuery(questionText);
}

async function executeQuery(queryText) {
  const welcome = document.getElementById('welcomeBox');
  if (welcome) welcome.style.display = 'none';

  // 1. Render User Message
  appendMessageBubble('user', queryText);

  // 2. Render Typing Indicator
  const typingId = appendTypingIndicator();

  const topK = parseInt(document.getElementById('sliderTopK').value) || 3;
  const docFilter = document.getElementById('docScopeSelect').value || null;

  try {
    const res = await fetch('/api/v1/chat/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query: queryText,
        session_id: currentSessionId,
        top_k: topK,
        doc_id: docFilter
      })
    });
    const json = await res.json();
    
    removeTypingIndicator(typingId);

    if (json.success) {
      const data = json.data;
      appendMessageBubble('assistant', data.answer, data.citations);
    } else {
      appendMessageBubble('assistant', 'Sorry, an error occurred processing your query.');
    }
  } catch (err) {
    removeTypingIndicator(typingId);
    appendMessageBubble('assistant', 'Network error reaching RAG query server.');
  }
}

// --- Render Message Bubble ---
function appendMessageBubble(role, content, citations = []) {
  const container = document.getElementById('chatMessagesBox');
  const bubble = document.createElement('div');
  bubble.className = `message-bubble message-${role}`;

  let htmlContent = `<div class="message-content">${formatMessageText(content)}</div>`;

  if (citations && citations.length > 0) {
    htmlContent += `<div class="citations-container"><p style="font-size: 0.75rem; color: var(--text-muted); font-weight: 600; margin-bottom: 4px;">SOURCE CITATIONS:</p>`;
    citations.forEach(c => {
      const key = `${c.doc_id}_${c.chunk_id}`;
      allCitationsMap[key] = c;

      htmlContent += `
        <button class="citation-badge" onclick="openCitationModal('${key}')">
          📌 ${c.ref_id} ${c.filename} (Page ${c.page_number} • ${c.similarity_score}%)
        </button>
      `;
    });
    htmlContent += `</div>`;
  }

  bubble.innerHTML = htmlContent;
  container.appendChild(bubble);
  container.scrollTop = container.scrollHeight;
}

function formatMessageText(text) {
  if (!text) return '';
  // Basic formatting: bold, bullet points
  let formatted = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  formatted = formatted.replace(/• (.*?)\n/g, '<li>$1</li>');
  formatted = formatted.replace(/\n/g, '<br>');
  return formatted;
}

function appendTypingIndicator() {
  const container = document.getElementById('chatMessagesBox');
  const indicator = document.createElement('div');
  const id = `typing-${Date.now()}`;
  indicator.id = id;
  indicator.className = 'message-bubble message-assistant';
  indicator.innerHTML = `<div class="typing-indicator"><span>.</span><span>.</span><span>.</span> RAG searching & synthesizing</div>`;
  container.appendChild(indicator);
  container.scrollTop = container.scrollHeight;
  return id;
}

function removeTypingIndicator(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

// --- Citation Inspector Modal ---
function openCitationModal(citationKey) {
  const cit = allCitationsMap[citationKey];
  if (!cit) return;

  document.getElementById('modalDocTitle').innerText = `${cit.filename} (Page ${cit.page_number})`;
  document.getElementById('modalCitationSub').innerText = `Ref ID: ${cit.ref_id} | Document ID: ${cit.doc_id}`;
  document.getElementById('modalScoreBadge').innerText = `${cit.similarity_score}% Vector Cosine Match`;
  document.getElementById('modalChunkId').innerText = `Chunk: ${cit.chunk_id}`;
  document.getElementById('modalSnippetText').innerText = cit.snippet;

  document.getElementById('citationModal').classList.add('active');
}

function closeCitationModal() {
  document.getElementById('citationModal').classList.remove('active');
}

// --- Drag & Drop PDF Upload ---
function setupDragAndDrop() {
  const dropZone = document.getElementById('dropZone');
  if (!dropZone) return;

  ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, e => {
      e.preventDefault();
      e.stopPropagation();
    }, false);
  });

  dropZone.addEventListener('drop', e => {
    const files = e.dataTransfer.files;
    if (files.length > 0) uploadPDFFile(files[0]);
  });
}

function handlePDFUpload(event) {
  const files = event.target.files;
  if (files.length > 0) uploadPDFFile(files[0]);
}

async function uploadPDFFile(file) {
  if (!file || !file.name.toLowerCase().endsWith('.pdf')) {
    alert('Please upload a valid .pdf file.');
    return;
  }

  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await fetch('/api/v1/documents/upload', {
      method: 'POST',
      body: formData
    });
    const json = await res.json();
    if (json.success) {
      alert(`Successfully indexed "${json.data.filename}" into ${json.data.total_chunks} text chunks!`);
      await loadDocuments();
      switchTab('chat');
    } else {
      alert(json.error || 'Failed to parse PDF.');
    }
  } catch (err) {
    alert('Error uploading PDF document.');
  }
}

// --- Seed Demo KB ---
async function seedDemoKB() {
  try {
    const res = await fetch('/api/v1/seed', { method: 'POST' });
    const json = await res.json();
    if (json.success) {
      alert(json.message);
      currentSessionId = json.session_id;
      await loadDocuments();
      await loadChatSessions();
      switchTab('chat');
    }
  } catch (err) {
    alert('Failed to seed demo knowledge base.');
  }
}
