const chatForm = document.getElementById('chat-form');
const queryInput = document.getElementById('query-input');
const sendBtn = document.getElementById('send-btn');
const messagesArea = document.getElementById('messages-area');
const sourcesPanel = document.getElementById('sources-panel');
const sourcesList = document.getElementById('sources-list');
const sourceCount = document.getElementById('source-count');
const toggleSourcesBtn = document.getElementById('toggle-sources-btn');
const closeSourcesBtn = document.getElementById('close-sources-btn');
const newChatBtn = document.getElementById('new-chat-btn');


function syncInitialSourcesDrawer() {
    if (window.innerWidth <= 960) {
        sourcesPanel.classList.add('collapsed');
    }
}
syncInitialSourcesDrawer();
// Auto-resize textarea
queryInput.addEventListener('input', () => {
    queryInput.style.height = 'auto';
    queryInput.style.height = Math.min(queryInput.scrollHeight, 140) + 'px';
});

// Submit on Enter (Shift+Enter for new line)
queryInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        chatForm.dispatchEvent(new Event('submit'));
    }
});

// Toggle Sources Drawer
toggleSourcesBtn.addEventListener('click', () => {
    sourcesPanel.classList.toggle('collapsed');
});
closeSourcesBtn.addEventListener('click', () => {
    sourcesPanel.classList.add('collapsed');
});

// Sample query buttons
document.querySelectorAll('.sample-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        queryInput.value = btn.dataset.query;
        chatForm.dispatchEvent(new Event('submit'));
    });
});

// Reset Chat
newChatBtn.addEventListener('click', () => {
    messagesArea.innerHTML = `
        <div class="welcome-card">
            <div class="welcome-icon">🩺</div>
            <h3>How can I assist with your clinical query?</h3>
            <p>Ask a question below. I will retrieve relevant medical literature, rerank the top 3 passages, and synthesize an answer strictly from the verified context.</p>
        </div>
    `;
    sourcesList.innerHTML = `<div class="empty-sources">Submit a query to inspect the Cohere-reranked passages used to generate the answer.</div>`;
    sourceCount.textContent = '0';
});

function appendMessage(role, text) {
    const welcome = messagesArea.querySelector('.welcome-card');
    if (welcome) welcome.remove();

    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}`;

    const bubble = document.createElement('div');
    bubble.className = 'bubble';

    if (role === 'assistant') {
        // Highlight fallback message defined in your prompt
        if (text.toLowerCase().includes("i dont have enough context") || text.toLowerCase().includes("i don't have enough context")) {
            bubble.classList.add('insufficient-context');
        }
        bubble.innerHTML = marked.parse(text);
    } else {
        bubble.textContent = text;
    }

    msgDiv.appendChild(bubble);
    messagesArea.appendChild(msgDiv);
    messagesArea.scrollTop = messagesArea.scrollHeight;
}

function showPipelineLoader() {
    const loaderDiv = document.createElement('div');
    loaderDiv.className = 'message assistant';
    loaderDiv.id = 'active-loader';
    loaderDiv.innerHTML = `
        <div class="pipeline-loader">
            <div class="spinner"></div>
            <span id="loader-step">Understanding your query...</span>
        </div>
    `;
    messagesArea.appendChild(loaderDiv);
    messagesArea.scrollTop = messagesArea.scrollHeight;

    // Simulate visual progression through your LangGraph nodes
    const steps = [
        { time: 2000, text: 'Extracting the right content for you...' },
        { time: 2000, text: 'Generating the final response...' }
    ];
    const timers = steps.map(s => setTimeout(() => {
        const el = document.getElementById('loader-step');
        if (el) el.textContent = s.text;
    }, s.time));

    return () => {
        timers.forEach(clearTimeout);
        loaderDiv.remove();
    };
}
function formatMetadata(metadataArray = []) {
    if (!Array.isArray(metadataArray)) return [];

    const formatted = [];

    for (let i = 0; i < metadataArray.length; i++) {
        const meta = metadataArray[i] || {};
        const rawTitle = meta.title || 'Unknown Document';
        const rawSource = meta.source || meta.id || '';

        // "Pharmacology_Katzung" -> "Pharmacology Katzung"
        const cleanTitle = rawTitle.replace(/_/g, ' ').trim();

        // "MedRAG/textbooks" -> "MedRAG · Textbooks"
        const cleanSource = rawSource
            .split('/')
            .filter(Boolean)
            .map(part => part.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase()))
            .join(' · ');

        formatted.push({
            cleanTitle,
            cleanSource
        });
    }

    return formatted;
}


function renderSources(sources = []) {
    const list = Array.isArray(sources) ? sources : [];
    sourceCount.textContent = list.length;

    if (list.length === 0) {
        sourcesList.innerHTML = `<div class="empty-sources">No relevant documents were returned for this query.</div>`;
        return;
    }

    console.log(sources)
    // const formattedMeta = formatMetadata(list.map(src => src.metadata || {}));

    sourcesList.innerHTML = list.map((src, idx) => {
        console.log(src)
        const { cleanTitle, cleanSource } = src || {
            cleanTitle: 'Unknown Document',
            cleanSource: ''
        };

        return `
            <div class="source-card">
                <span class="source-rank">Rank #${idx + 1}</span>
                <div class="source-title">${escapeHtml(cleanTitle)}</div>
                ${cleanSource ? `<div class="source-collection">${escapeHtml(cleanSource)}</div>` : ''}
                <div class="source-content">${escapeHtml(src.content || '')}</div>
            </div>
        `;
    }).join('');

    sourcesPanel.classList.remove('collapsed');
}

function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const query = queryInput.value.trim();
    if (!query) return;

    // Reset input
    queryInput.value = '';
    queryInput.style.height = 'auto';
    sendBtn.disabled = true;

    appendMessage('user', query);
    const removeLoader = showPipelineLoader();

    try {
        const response = await fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query })
        });
            
        const data = await response.json();
        
        removeLoader();

        if (!response.ok) {
            throw new Error(data.detail || 'Failed to retrieve response');
        }

        appendMessage('assistant', data.answer);
        const formatted_meta_data=formatMetadata(data.sources)
        // console.log(formatted_meta_data)
        renderSources(formatted_meta_data);
    } catch (err) {
        removeLoader();
        appendMessage('assistant', `⚠️ **System Error:** ${err.message}`);
    } finally {
        sendBtn.disabled = false;
        queryInput.focus();
    }
});