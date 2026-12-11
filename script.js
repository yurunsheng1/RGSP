const viewer = document.querySelector('#image-viewer');
const preview = viewer.querySelector('img');
for (const button of document.querySelectorAll('[data-image]')) {
  button.addEventListener('click', () => {
    preview.src = button.dataset.image;
    preview.alt = button.querySelector('img').alt;
    viewer.showModal();
    document.body.classList.add('modal-open');
  });
}
viewer.querySelector('.close-viewer').addEventListener('click', () => viewer.close());
viewer.addEventListener('click', event => { if (event.target === viewer) viewer.close(); });
viewer.addEventListener('close', () => document.body.classList.remove('modal-open'));
