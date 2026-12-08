/* ============================================================
   Лабораторна №2. Робота з DOM. jQuery — TODO-додаток
   ============================================================ */

const classNames = {
  TODO_ITEM: 'todo-container',
  TODO_CHECKBOX: 'todo-checkbox',
  TODO_TEXT: 'todo-text',
  TODO_DELETE: 'todo-delete',
}

// Посилання на <ul id="todo-list"> (jQuery-об'єкт)
const list = $('#todo-list')

// Унікальний лічильник id. Він ТІЛЬКИ росте (не залежить від кількості
// пунктів у списку), тому після видалення id ніколи не повторяться.
let count = 0


/* ---------- 1. ДОДАВАННЯ ПУНКТУ ---------- */

// Створює один пункт списку і додає його в DOM.
// Окрема функція, бо її використовують і кнопка "Add Item", і AJAX.
function createTodo(text, checked = false) {
  const id = count++

  // <li id="todo-N" class="todo-container"> — спочатку прихований (для анімації)
  const newToDoElement = $('<li></li>')
    .attr('id', 'todo-' + id)
    .addClass(classNames.TODO_ITEM)
    .hide()

  // Чекбокс: клас track-checkbox потрібен, щоб знайти всі чекбокси
  const checkbox = $('<input>')
    .attr('type', 'checkbox')
    .addClass(classNames.TODO_CHECKBOX + ' track-checkbox')
    .prop('checked', checked)
    .on('change', function () {
      // перекреслюємо текст, коли пункт відмічено
      newToDoElement.toggleClass('done', this.checked)
      updateCounts()
    })

  // Текст задачі. .text() (а не .html()) — захист від XSS
  const todoText = $('<span></span>').addClass(classNames.TODO_TEXT).text(text)

  // Кнопка видалення
  const delButton = $('<button></button>')
    .attr('id', 'del-' + id)
    .addClass(classNames.TODO_DELETE)
    .text('delete me')
    .on('click', deleteToDo.bind(this, id))

  newToDoElement.toggleClass('done', checked)
  newToDoElement.append(checkbox, todoText, delButton)

  list.append(newToDoElement)
  newToDoElement.slideDown(250) // анімація появи
  updateCounts()
}

// Викликається кнопкою "Add Item" та клавішею Enter
function addItem() {
  const inputValue = $('#item-input').val().trim()

  // Перевірка: порожній рядок не додаємо
  if (inputValue === '') {
    $('#item-input').addClass('input-error')
    setTimeout(() => $('#item-input').removeClass('input-error'), 600)
    showMessage('Введіть текст задачі!', 'error')
    return
  }

  createTodo(inputValue)
  $('#item-input').val('').focus()
}


/* ---------- 2. ВИДАЛЕННЯ ПУНКТУ ---------- */

function deleteToDo(j) {
  const toDo = $('#todo-' + j)
  // Спочатку плавно згортаємо, а коли анімація закінчилась — видаляємо з DOM
  toDo.slideUp(250, function () {
    $(this).remove()
    updateCounts() // оновлюємо лічильники вже після видалення
  })
}


/* ---------- 3. ЛІЧИЛЬНИКИ ---------- */

function updateCounts() {
  const total = $('.track-checkbox').length            // усі пункти
  const tracked = $('.track-checkbox:checked').length  // відмічені
  const unchecked = total - tracked                    // невідмічені

  $('#item-count').text(total)
  $('#tracked').text(tracked)
  $('#unchecked-count').text(unchecked)
}


/* ---------- 4. ПОВІДОМЛЕННЯ (анімація fade) ---------- */

function showMessage(text, type) {
  $('#message')
    .stop(true, true)                 // скасувати попередню анімацію
    .removeClass('error success')
    .addClass(type)
    .text(text)
    .fadeIn(200)
    .delay(2000)
    .fadeOut(400)
}


/* ---------- 5. AJAX: завантаження задач із зовнішнього API ---------- */

function loadFromApi() {
  const btn = $('#load-btn')
  btn.prop('disabled', true).text('Loading...')

  $.ajax({
    url: 'https://jsonplaceholder.typicode.com/todos',
    method: 'GET',
    data: { _limit: 5 },   // отримати лише 5 задач
    dataType: 'json',
    success: function (data) {
      data.forEach(function (item) {
        createTodo(item.title, item.completed)
      })
      showMessage('Завантажено задач: ' + data.length, 'success')
    },
    error: function (xhr, status, error) {
      showMessage('Помилка запиту: ' + (error || status), 'error')
    },
    complete: function () {
      btn.prop('disabled', false).text('Load from API')
    },
  })
}


/* ---------- 6. ПІДПИСКА НА ПОДІЇ (після завантаження DOM) ---------- */

$(function () {
  $('#add-btn').on('click', addItem)
  $('#load-btn').on('click', loadFromApi)

  // Enter у полі вводу теж додає пункт
  $('#item-input').on('keydown', function (event) {
    if (event.key === 'Enter') {
      addItem()
    }
  })

  updateCounts()
})