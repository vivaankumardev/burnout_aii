/* ============================================
   BurnoutIQ — Shared Application JavaScript
   ============================================ */

// ── Constants ──
const HEALTHY_BASELINES = {
  study_hours: 4.5, attendance: 88.0, gpa: 8.5, exams: 2, backlog: 0.5,
  sleep: 7.8, screen: 3.0, exercise: 5.0, pressure: 3.5, parental: 4.0,
  financial: 3.0, social: 8.0
};

const PRESETS = {
  healthy: { study: 4.5, attendance: 90, gpa: 8.7, exams: 2, backlog: 0, sleep: 8.0, screen: 2.5, exercise: 5.5, pressure: 3, parental: 3, financial: 2, social: 8 },
  exam: { study: 8.0, attendance: 85, gpa: 7.9, exams: 5, backlog: 3, sleep: 5.5, screen: 4.5, exercise: 2.0, pressure: 8, parental: 6, financial: 4, social: 6 },
  crisis: { study: 10.5, attendance: 65, gpa: 5.4, exams: 5, backlog: 7, sleep: 3.8, screen: 8.0, exercise: 0.5, pressure: 9, parental: 9, financial: 8, social: 2 },
  disengaged: { study: 2.0, attendance: 58, gpa: 6.2, exams: 2, backlog: 6, sleep: 6.5, screen: 9.0, exercise: 1.0, pressure: 5, parental: 6, financial: 7, social: 3 },
  financial: { study: 5.0, attendance: 76, gpa: 7.1, exams: 3, backlog: 4, sleep: 5.0, screen: 4.0, exercise: 1.5, pressure: 7, parental: 7, financial: 10, social: 5 }
};

const SAMPLE_STUDENTS = [
  { id: "STU_1000", year: "1st Year", study: 7.6, att: 93.4, gpa: 8.74, sleep: 7.1, backlog: 1, screen: 4.0, exercise: 3.5, pressure: 6, parental: 5, financial: 4, social: 7, score: 62.7, risk: 1 },
  { id: "STU_1001", year: "1st Year", study: 5.5, att: 84.5, gpa: 7.94, sleep: 7.2, backlog: 1, screen: 3.5, exercise: 4.0, pressure: 5, parental: 5, financial: 4, social: 6, score: 53.5, risk: 1 },
  { id: "STU_1002", year: "4th Year", study: 3.5, att: 84.0, gpa: 9.25, sleep: 6.8, backlog: 3, screen: 5.0, exercise: 2.5, pressure: 6, parental: 6, financial: 5, social: 5, score: 45.3, risk: 1 },
  { id: "STU_1003", year: "1st Year", study: 5.8, att: 91.8, gpa: 8.00, sleep: 6.6, backlog: 3, screen: 4.5, exercise: 3.0, pressure: 5, parental: 5, financial: 3, social: 7, score: 49.0, risk: 1 },
  { id: "STU_1005", year: "3rd Year", study: 3.3, att: 95.5, gpa: 8.19, sleep: 7.7, backlog: 2, screen: 3.0, exercise: 5.0, pressure: 4, parental: 4, financial: 3, social: 8, score: 40.2, risk: 1 },
  { id: "STU_1007", year: "3rd Year", study: 1.1, att: 91.7, gpa: 8.69, sleep: 4.3, backlog: 1, screen: 6.0, exercise: 1.0, pressure: 7, parental: 6, financial: 5, social: 4, score: 66.7, risk: 2 },
  { id: "STU_1012", year: "4th Year", study: 2.8, att: 78.6, gpa: 8.26, sleep: 5.4, backlog: 3, screen: 5.5, exercise: 2.0, pressure: 7, parental: 7, financial: 6, social: 4, score: 71.5, risk: 2 },
  { id: "STU_1015", year: "2nd Year", study: 4.8, att: 92.0, gpa: 8.80, sleep: 8.2, backlog: 0, screen: 2.5, exercise: 6.0, pressure: 3, parental: 3, financial: 2, social: 9, score: 26.5, risk: 0 }
];

const MOTIVATIONAL_QUOTES = [
  "The secret of getting ahead is getting started. — Mark Twain",
  "It does not matter how slowly you go as long as you do not stop. — Confucius",
  "Education is the most powerful weapon which you can use to change the world. — Nelson Mandela",
  "Success is not final, failure is not fatal: it is the courage to continue that counts. — Winston Churchill",
  "The only way to do great work is to love what you do. — Steve Jobs",
  "Believe you can and you're halfway there. — Theodore Roosevelt",
  "Your limitation—it's only your imagination.",
  "Push yourself, because no one else is going to do it for you.",
  "Great things never come from comfort zones.",
  "Dream it. Wish it. Do it.",
  "Don't stop when you're tired. Stop when you're done.",
  "Wake up with determination. Go to bed with satisfaction.",
  "The harder you work for something, the greater you'll feel when you achieve it.",
  "Don't wait for opportunity. Create it.",
  "Take care of your body. It's the only place you have to live. — Jim Rohn",
  "Rest when you're weary. Refresh and renew yourself, your body, your mind, your spirit.",
  "Almost everything will work again if you unplug it for a few minutes, including you.",
  "You don't have to be great to start, but you have to start to be great. — Zig Ziglar",
  "Learning is not attained by chance, it must be sought for with ardor. — Abigail Adams",
  "Balance is not something you find, it's something you create. — Jana Kingsford",
  "Self-care is not selfish. You cannot serve from an empty vessel.",
  "Small progress is still progress.",
  "Invest in your mind. Invest in your health. Invest in yourself."
];

// ── Theme Management ──
function initTheme() {
  const saved = localStorage.getItem('burnoutiq-theme');
  if (saved) {
    document.documentElement.setAttribute('data-theme', saved);
  } else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
    document.documentElement.setAttribute('data-theme', 'dark');
  }
}

function toggleTheme() {
  const current = document.documentElement.getAttribute('data-theme');
  const next = current === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('burnoutiq-theme', next);
}

// ── Sidebar ──
function initSidebar() {
  highlightActiveNav();
  const saved = localStorage.getItem('burnoutiq-sidebar');
  if (window.innerWidth <= 1024) {
    closeSidebar();
  } else if (saved === 'collapsed') {
    // Desktop collapsed state could be supported
  }
}

function toggleSidebar() {
  const sidebar = document.getElementById('sidebar');
  const overlay = document.getElementById('sidebarOverlay');
  if (!sidebar) return;
  sidebar.classList.toggle('open');
  if (overlay) overlay.classList.toggle('show');
}

function closeSidebar() {
  const sidebar = document.getElementById('sidebar');
  const overlay = document.getElementById('sidebarOverlay');
  if (sidebar) sidebar.classList.remove('open');
  if (overlay) overlay.classList.remove('show');
}

function highlightActiveNav() {
  const path = window.location.pathname.split('/').pop() || 'index.html';
  document.querySelectorAll('.nav-item').forEach(item => {
    const href = item.getAttribute('href');
    if (href === path || (path === '' && href === 'index.html')) {
      item.classList.add('active');
    } else {
      item.classList.remove('active');
    }
  });
}

// ── Toast System ──
function showToast(message, type = 'info', duration = 3000) {
  let container = document.querySelector('.toast-container');
  if (!container) {
    container = document.createElement('div');
    container.className = 'toast-container';
    document.body.appendChild(container);
  }
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  const icons = { info: 'ℹ️', success: '✅', warning: '⚠️', error: '❌' };
  toast.innerHTML = `
    <span>${icons[type] || 'ℹ️'}</span>
    <span>${message}</span>
    <button class="toast-dismiss" onclick="this.parentElement.remove()">×</button>
  `;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateY(10px)';
    toast.style.transition = 'all 0.3s';
    setTimeout(() => toast.remove(), 300);
  }, duration);
}

// ── LocalStorage Utilities ──
function saveAssessmentData(data) {
  data.timestamp = new Date().toISOString();
  localStorage.setItem('burnoutiq-assessment', JSON.stringify(data));
  // Also append to history
  const history = getAssessmentHistory();
  history.push(data);
  localStorage.setItem('burnoutiq-history', JSON.stringify(history));
}

function getAssessmentData() {
  const data = localStorage.getItem('burnoutiq-assessment');
  return data ? JSON.parse(data) : null;
}

function getAssessmentHistory() {
  const data = localStorage.getItem('burnoutiq-history');
  return data ? JSON.parse(data) : [];
}

function saveProfileData(data) {
  localStorage.setItem('burnoutiq-profile', JSON.stringify(data));
}

function getProfileData() {
  const data = localStorage.getItem('burnoutiq-profile');
  return data ? JSON.parse(data) : {};
}

function saveCompletedRecs(recs) {
  localStorage.setItem('burnoutiq-completed-recs', JSON.stringify(recs));
}

function getCompletedRecs() {
  const data = localStorage.getItem('burnoutiq-completed-recs');
  return data ? JSON.parse(data) : [];
}

function clearAllData() {
  localStorage.removeItem('burnoutiq-assessment');
  localStorage.removeItem('burnoutiq-history');
  localStorage.removeItem('burnoutiq-profile');
  localStorage.removeItem('burnoutiq-completed-recs');
}

// ── Burnout Score Calculator (EXACT FORMULA) ──
function calculateBurnoutScore(params) {
  const { study, attendance, gpa, exams, backlog, sleep, screen, exercise, pressure, parental, financial, social } = params;

  const sleepDeficit = Math.pow(Math.max(0, 8.0 - sleep), 1.3);
  const overstudy = Math.max(0, study - 6.5) * (1.0 + sleepDeficit * 0.15);

  const exhaustionRaw = (sleepDeficit * 6.5) + (pressure * 4.2) + (overstudy * 3.5) + (screen * 2.2) + (exams * 3.0);
  const cynicismRaw = (Math.max(0, 85 - attendance) * 0.7 * 1.2) + (backlog * 4.8) + (financial * 3.2) + (parental * 2.6);
  const inefficacyRaw = (Math.max(0, 8.5 - gpa) * 6.5 * 1.5) + ((10 - social) * 4.0);
  const bufferingRaw = (social * 3.2) + (exercise * 2.1) + (Math.max(0, sleep - 7.0) * 2.5);

  let compositeScore = (0.52 * exhaustionRaw) + (0.40 * cynicismRaw) + (0.24 * inefficacyRaw) - (0.65 * bufferingRaw) + 18.0;
  compositeScore = Math.min(100.0, Math.max(0.0, compositeScore));

  let riskLevel, riskLabel;
  if (compositeScore >= 65.0) {
    riskLevel = 2;
    riskLabel = 'High Risk';
  } else if (compositeScore >= 40.0) {
    riskLevel = 1;
    riskLabel = 'Moderate Risk';
  } else {
    riskLevel = 0;
    riskLabel = 'Low Risk';
  }

  const normExhaustion = Math.min(100, Math.max(0, exhaustionRaw * 1.1));
  const normCynicism = Math.min(100, Math.max(0, cynicismRaw * 1.1));
  const normInefficacy = Math.min(100, Math.max(0, inefficacyRaw * 1.2));
  const normResilience = Math.min(100, Math.max(0, bufferingRaw * 1.8));

  return {
    compositeScore: Math.round(compositeScore * 10) / 10,
    riskLevel,
    riskLabel,
    exhaustionRaw,
    cynicismRaw,
    inefficacyRaw,
    bufferingRaw,
    normExhaustion: Math.round(normExhaustion * 10) / 10,
    normCynicism: Math.round(normCynicism * 10) / 10,
    normInefficacy: Math.round(normInefficacy * 10) / 10,
    normResilience: Math.round(normResilience * 10) / 10
  };
}

// ── Recommendation Generator ──
function generateRecommendations(params) {
  const { sleep, backlog, pressure, social, screen, exercise, study, attendance, gpa, financial, parental } = params;
  const recs = [];

  if (sleep < 6.0) {
    recs.push({
      category: 'Sleep & Recovery', urgency: 'high', icon: '🌙',
      title: `Severe Sleep Deficit: ${sleep.toFixed(1)} hrs/night`,
      finding: `You're sleeping only ${sleep.toFixed(1)} hrs/night — well below the healthy baseline of 7.8 hrs.`,
      action: 'Set a fixed 11 PM digital curfew. Aim for 7.5-8 hours of non-negotiable sleep to restore cognitive function and emotional regulation.',
      priority: 1
    });
  } else if (sleep < 7.0) {
    recs.push({
      category: 'Sleep & Recovery', urgency: 'medium', icon: '🌙',
      title: `Sub-optimal Sleep: ${sleep.toFixed(1)} hrs/night`,
      finding: `Your sleep of ${sleep.toFixed(1)} hrs/night is below optimal levels.`,
      action: 'Extend your bedtime by 45-60 minutes. Avoid late-night study sessions that yield diminishing returns.',
      priority: 3
    });
  }

  if (backlog >= 4) {
    recs.push({
      category: 'Workload Management', urgency: 'high', icon: '📋',
      title: `${backlog} Pending Assignments Creating Cognitive Overload`,
      finding: `You have ${backlog} overdue assignments causing continuous mental burden.`,
      action: 'Apply the Eisenhower Matrix: break tasks into 25-minute Pomodoro sprints. Contact instructors for structured deadline extensions on lower-weight tasks.',
      priority: 1
    });
  }

  if (pressure >= 7.5) {
    recs.push({
      category: 'Stress Management', urgency: 'high', icon: '🧠',
      title: `Academic Pressure at ${pressure}/10`,
      finding: `Your perceived academic stress is at ${pressure}/10 — entering the high-strain zone.`,
      action: 'Transition to Active Recall and Spaced Repetition (use Anki/flashcards). This can reduce study time by 30% while improving retention.',
      priority: 1
    });
  }

  if (social <= 4.5) {
    recs.push({
      category: 'Social Support', urgency: 'high', icon: '🤝',
      title: `Social Support at ${social}/10 — Critically Low`,
      finding: `Your peer support buffer of ${social}/10 is severely depleted.`,
      action: 'Join departmental study circles or campus counseling. Collaborative study reduces cynicism and improves engagement.',
      priority: 2
    });
  }

  if (screen >= 6.0) {
    recs.push({
      category: 'Digital Wellness', urgency: 'medium', icon: '📱',
      title: `${screen.toFixed(1)} hrs/day Recreational Screen Time`,
      finding: `Excessive non-academic screen time is degrading attention span and sleep quality.`,
      action: 'Use website blockers during study hours. Replace evening scrolling with offline relaxation or reading.',
      priority: 3
    });
  }

  if (exercise < 2.0) {
    recs.push({
      category: 'Physical Wellness', urgency: 'medium', icon: '🏃',
      title: `Only ${exercise.toFixed(1)} hrs/week Physical Activity`,
      finding: `Sedentary lifestyle missing neuroprotective cortisol regulation benefits.`,
      action: 'Incorporate 20-30 minutes of brisk walking or moderate exercise 3-4 times per week.',
      priority: 3
    });
  }

  if (attendance < 75) {
    recs.push({
      category: 'Academic Habits', urgency: 'high', icon: '🏫',
      title: `Attendance at ${attendance}% — Below Minimum`,
      finding: `Your attendance is below the typical 75% mandatory threshold.`,
      action: 'Prioritize attending lectures. Missing classes compounds academic cynicism and disengagement.',
      priority: 2
    });
  }

  if (financial >= 7) {
    recs.push({
      category: 'Financial Wellness', urgency: 'medium', icon: '💰',
      title: `Financial Stress at ${financial}/10`,
      finding: `High financial pressure is contributing to overall burnout risk.`,
      action: 'Explore campus financial aid, scholarships, or part-time work programs. Seek guidance from student services.',
      priority: 3
    });
  }

  if (recs.length === 0) {
    recs.push({
      category: 'Maintenance', urgency: 'low', icon: '✨',
      title: 'Balanced Study-Life Rhythm',
      finding: 'Your study habits, sleep, and support systems are in healthy equilibrium.',
      action: 'Continue your current practices. Monitor for changes during high-stress periods like exams.',
      priority: 5
    });
  }

  return recs.sort((a, b) => a.priority - b.priority);
}

// ── Utility Functions ──
function formatDate(date) {
  return new Date(date).toLocaleDateString('en-US', {
    weekday: 'long', year: 'numeric', month: 'long', day: 'numeric'
  });
}

function formatShortDate(date) {
  return new Date(date).toLocaleDateString('en-US', {
    month: 'short', day: 'numeric', year: 'numeric'
  });
}

function getGreeting() {
  const hour = new Date().getHours();
  if (hour < 12) return 'Good Morning';
  if (hour < 17) return 'Good Afternoon';
  return 'Good Evening';
}

function generateMotivationalQuote() {
  return MOTIVATIONAL_QUOTES[Math.floor(Math.random() * MOTIVATIONAL_QUOTES.length)];
}

function animateNumber(element, start, end, duration = 800) {
  const startTime = performance.now();
  const diff = end - start;
  function update(currentTime) {
    const elapsed = currentTime - startTime;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    const current = start + diff * eased;
    element.textContent = Number.isInteger(end) ? Math.round(current) : current.toFixed(1);
    if (progress < 1) requestAnimationFrame(update);
  }
  requestAnimationFrame(update);
}

function debounce(fn, delay = 300) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
}

function getRiskColor(level) {
  if (level === 2) return 'var(--danger)';
  if (level === 1) return 'var(--warning)';
  return 'var(--success)';
}

function getRiskClass(level) {
  if (level === 2) return 'danger';
  if (level === 1) return 'warning';
  return 'success';
}

function getRiskBgColor(level) {
  if (level === 2) return 'var(--danger-light)';
  if (level === 1) return 'var(--warning-light)';
  return 'var(--success-light)';
}

// ── Generate Realistic Sample Data ──
function generateWeeklyStudyData(days = 7) {
  const data = [];
  const labels = [];
  const now = new Date();
  for (let i = days - 1; i >= 0; i--) {
    const d = new Date(now);
    d.setDate(d.getDate() - i);
    labels.push(d.toLocaleDateString('en-US', { weekday: 'short' }));
    const isWeekend = d.getDay() === 0 || d.getDay() === 6;
    const base = isWeekend ? 2.5 : 4.5;
    data.push(Math.round((base + (Math.random() * 3 - 1)) * 10) / 10);
  }
  return { labels, data };
}

function generateSleepData(days = 7) {
  const data = [];
  for (let i = 0; i < days; i++) {
    data.push(Math.round((6.5 + Math.random() * 2.5) * 10) / 10);
  }
  return data;
}

function generateStressData(days = 7) {
  const data = [];
  let level = 4 + Math.random() * 2;
  for (let i = 0; i < days; i++) {
    level += (Math.random() - 0.5) * 1.5;
    level = Math.max(2, Math.min(9, level));
    data.push(Math.round(level * 10) / 10);
  }
  return data;
}

// ── Page Initialization ──
document.addEventListener('DOMContentLoaded', () => {
  initTheme();
  initSidebar();

  // Close sidebar on overlay click
  const overlay = document.getElementById('sidebarOverlay');
  if (overlay) {
    overlay.addEventListener('click', closeSidebar);
  }

  // Handle responsive sidebar
  window.addEventListener('resize', () => {
    if (window.innerWidth > 1024) {
      const sidebar = document.getElementById('sidebar');
      if (sidebar) sidebar.classList.remove('open');
      const overlay = document.getElementById('sidebarOverlay');
      if (overlay) overlay.classList.remove('show');
    }
  });
});
