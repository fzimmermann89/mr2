// Scroll the current page into view in the sidebar if it is not visible.
window.addEventListener('load', () => {
  const sidebar = document.querySelector('.sidebar-scroll');
  const current = document.querySelector('.sidebar-tree .current-page > .reference');
  if (!sidebar || !current) return;
  const offset = current.getBoundingClientRect().top - sidebar.getBoundingClientRect().top;
  if (offset < 0 || offset > sidebar.clientHeight - current.offsetHeight) {
    sidebar.scrollTop += offset - sidebar.clientHeight / 3;
  }
});

// Keep the breadcrumbs out of the search result summaries.
window.addEventListener('DOMContentLoaded', () => {
  if (typeof Search === 'undefined') return;
  const htmlToText = Search.htmlToText;
  Search.htmlToText = (html, anchor) => htmlToText(html.replace(/<nav class="mr2-breadcrumbs"[\s\S]*?<\/nav>/, ''), anchor);
});
