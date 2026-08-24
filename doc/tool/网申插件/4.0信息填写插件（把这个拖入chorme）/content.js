// Chrome存储API封装，实现跨页面数据共享
const ResumeStorage = {
  // 获取简历数据
  async getResumeData() {
    try {
      return new Promise((resolve) => {
        chrome.storage.local.get(['resume_grouped_data'], (result) => {
          resolve(result.resume_grouped_data || null);
        });
      });
    } catch (error) {
      console.error('获取简历数据失败:', error);
      return null;
    }
  },

  // 设置简历数据
  async setResumeData(data) {
    try {
      return new Promise((resolve) => {
        chrome.storage.local.set({ resume_grouped_data: data }, () => {
          resolve(true);
        });
      });
    } catch (error) {
      console.error('设置简历数据失败:', error);
      return false;
    }
  },

  // 清除简历数据
  async clearResumeData() {
    try {
      return new Promise((resolve) => {
        chrome.storage.local.remove(['resume_grouped_data'], () => {
          resolve(true);
        });
      });
    } catch (error) {
      console.error('清除简历数据失败:', error);
      return false;
    }
  }
};

// 全局标志，防止重复创建
let isCreatingButtonContainer = false;
let isCreatingSidebar = false;
let buttonContainerCreated = false; // 标记按钮容器是否已创建

// 创建包含两个按钮的可拖拽容器
function createDraggableButtonContainer() {
  // 防止重复创建
  if (document.querySelector('.resume-button-container') || isCreatingButtonContainer || buttonContainerCreated) {
    return;
  }
  
  // 只在主窗口中创建，不在iframe中创建
  if (window !== window.top) {
    return;
  }
  
  // 清理可能存在的重复元素
  const existingContainers = document.querySelectorAll('.resume-button-container');
  if (existingContainers.length > 1) {
    // 保留第一个，删除其他的
    for (let i = 1; i < existingContainers.length; i++) {
      existingContainers[i].remove();
    }
  }
  
  isCreatingButtonContainer = true;
  
  const container = document.createElement('div');
  container.className = 'resume-button-container';
  container.style.position = 'fixed';
  container.style.right = '32px';
  container.style.bottom = '32px';
  container.style.zIndex = '9999';
  container.style.display = 'flex';
  container.style.flexDirection = 'column';
  container.style.alignItems = 'flex-end';
  container.style.gap = '16px';
  container.style.cursor = 'move';
  container.style.userSelect = 'none';
  
  // 创建蓝色悬浮按钮
  const floatBtn = document.createElement('div');
  floatBtn.className = 'resume-float-btn';
  floatBtn.title = '上传简历 Excel';
  floatBtn.style.cursor = 'pointer';
  floatBtn.innerHTML = `
<svg width="28" height="28" viewBox="0 0 28 28" fill="none">
  <rect x="4" y="4" width="20" height="20" rx="4" fill="#eaf6fb" stroke="#409eff" stroke-width="2"/>
  <rect x="8" y="8" width="12" height="3" rx="1.5" fill="#409eff"/>
  <rect x="8" y="13" width="8" height="2" rx="1" fill="#b3d8f7"/>
  <rect x="8" y="17" width="6" height="2" rx="1" fill="#b3d8f7"/>
  <rect x="18" y="17" width="2" height="2" rx="1" fill="#409eff"/>
  <rect x="18" y="13" width="2" height="2" rx="1" fill="#409eff"/>
  <rect x="20" y="20" width="2" height="2" rx="1" fill="#409eff"/>
  <rect x="6" y="20" width="2" height="2" rx="1" fill="#409eff"/>
</svg>
`;
  floatBtn.onclick = showUploadModal;
  
  // 创建隐藏/显示按钮
  const toggleBtn = document.createElement('div');
  toggleBtn.className = 'resume-toggle-dropdown-btn';
  toggleBtn.title = '显示右侧简历';
  toggleBtn.innerHTML = '显示简历';
  toggleBtn.style.background = '#fff';
  toggleBtn.style.border = '1px solid #bbb';
  toggleBtn.style.borderRadius = '8px';
  toggleBtn.style.width = '60px';
  toggleBtn.style.height = '32px';
  toggleBtn.style.display = 'flex';
  toggleBtn.style.alignItems = 'center';
  toggleBtn.style.justifyContent = 'center';
  toggleBtn.style.boxShadow = '0 2px 6px rgba(0,0,0,0.08)';
  toggleBtn.style.cursor = 'pointer';
  toggleBtn.style.fontSize = '13px';
  toggleBtn.style.userSelect = 'none';
  
  let hidden = true; // 默认隐藏状态
  toggleBtn.onclick = function() {
    hidden = !hidden;
    const sidebar = document.querySelector('.resume-global-sidebar');
    if (sidebar) {
      sidebar.style.display = hidden ? 'none' : 'flex';
    } else {
      // 如果侧边栏不存在，尝试创建它
      ResumeStorage.getResumeData().then(groupedData => {
        if (groupedData) {
          createGlobalSidebarCards(groupedData);
          const newSidebar = document.querySelector('.resume-global-sidebar');
          if (newSidebar) {
            newSidebar.style.display = 'flex';
            hidden = false;
          }
        }
      });
    }
    toggleBtn.title = hidden ? '显示右侧简历' : '隐藏右侧简历';
    toggleBtn.innerHTML = hidden ? '显示简历' : '隐藏简历';
  };
  
  // 将按钮添加到容器
  container.appendChild(floatBtn);
  container.appendChild(toggleBtn);
  
  // 实现拖拽功能
  let isDragging = false;
  let dragOffsetX = 0;
  let dragOffsetY = 0;
  
  container.onmousedown = function(e) {
    // 如果点击的是按钮本身，不启动拖拽
    if (e.target === floatBtn || e.target === toggleBtn || e.target.closest('.resume-float-btn') || e.target.closest('.resume-toggle-dropdown-btn')) {
      return;
    }
    
    isDragging = true;
    const rect = container.getBoundingClientRect();
    dragOffsetX = e.clientX - rect.left;
    dragOffsetY = e.clientY - rect.top;
    container.style.transition = 'none';
    document.body.style.userSelect = 'none';
    
    // 添加拖拽时的视觉反馈
    container.style.opacity = '0.8';
  };
  
  document.addEventListener('mousemove', function(e) {
    if (!isDragging) return;
    
    const newLeft = e.clientX - dragOffsetX;
    const newTop = e.clientY - dragOffsetY;
    
    // 限制在视窗范围内
    const maxLeft = window.innerWidth - container.offsetWidth;
    const maxTop = window.innerHeight - container.offsetHeight;
    
    container.style.left = Math.max(0, Math.min(newLeft, maxLeft)) + 'px';
    container.style.top = Math.max(0, Math.min(newTop, maxTop)) + 'px';
    container.style.right = 'auto';
    container.style.bottom = 'auto';
  });
  
  document.addEventListener('mouseup', function() {
    if (isDragging) {
      isDragging = false;
      container.style.transition = 'opacity 0.2s';
      container.style.opacity = '1';
      document.body.style.userSelect = '';
      
      // 只有当用户真正拖拽了（位置发生变化）才保存位置
      const rect = container.getBoundingClientRect();
      const currentRight = parseInt(container.style.right) || 32;
      const currentBottom = parseInt(container.style.bottom) || 32;
      
      // 检查是否从默认位置移动了
      if (Math.abs(rect.left - (window.innerWidth - currentRight - container.offsetWidth)) > 5 || 
          Math.abs(rect.top - (window.innerHeight - currentBottom - container.offsetHeight)) > 5) {
        localStorage.setItem('resume_button_container_position', JSON.stringify({
          left: rect.left,
          top: rect.top
        }));
      }
    }
  });
  
  // 恢复保存的位置（只有在用户之前拖拽过才恢复）
  const savedPosition = localStorage.getItem('resume_button_container_position');
  if (savedPosition) {
    try {
      const position = JSON.parse(savedPosition);
      // 检查保存的位置是否有效（在视窗范围内）
      if (position.left >= 0 && position.top >= 0 && 
          position.left <= window.innerWidth - 100 && 
          position.top <= window.innerHeight - 100) {
        container.style.left = position.left + 'px';
        container.style.top = position.top + 'px';
        container.style.right = 'auto';
        container.style.bottom = 'auto';
      } else {
        // 如果保存的位置无效，使用默认右下角位置
        container.style.right = '32px';
        container.style.bottom = '32px';
        container.style.left = 'auto';
        container.style.top = 'auto';
      }
    } catch (e) {
      // 如果解析失败，使用默认右下角位置
      container.style.right = '32px';
      container.style.bottom = '32px';
      container.style.left = 'auto';
      container.style.top = 'auto';
    }
  } else {
    // 如果没有保存的位置，确保使用默认右下角位置
    container.style.right = '32px';
    container.style.bottom = '32px';
    container.style.left = 'auto';
    container.style.top = 'auto';
  }
  
  document.body.appendChild(container);
  isCreatingButtonContainer = false;
  buttonContainerCreated = true; // 标记已创建
}

// 悬浮按钮（已废弃，保留函数签名避免错误）
function createFloatButton() {
  // 这个函数现在由createDraggableButtonContainer替代
  return;
}

// 解析分组数据，保持Excel中的原始顺序
function parseGroupedCSVData(rawRows) {
  const grouped = {};
  const groupOrder = []; // 记录分组的出现顺序
  const fieldOrder = {}; // 记录每个分组内字段的出现顺序
  
  for (const row of rawRows) {
    if (row.length < 3) continue;
    const [group, key, value] = row;
    if (!group || !key) continue;
    
    // 记录分组顺序
    if (!grouped[group]) {
      grouped[group] = {};
      groupOrder.push(group);
      fieldOrder[group] = [];
    }
    
    // 记录字段顺序
    if (!fieldOrder[group].includes(key)) {
      fieldOrder[group].push(key);
    }
    
    grouped[group][key] = value;
  }
  
  // 返回包含顺序信息的数据结构
  return {
    data: grouped,
    groupOrder: groupOrder,
    fieldOrder: fieldOrder
  };
}

// 上传弹窗内文件解析部分，支持三列分组
function showUploadModal() {
  if (document.querySelector('.resume-upload-mask')) return;
  const mask = document.createElement('div');
  mask.className = 'resume-upload-mask';
  mask.innerHTML = `
    <div class="resume-upload-modal">
      <span class="resume-upload-close" title="关闭">&times;</span>
      <h3>上传简历表格</h3>
      <input type="file" accept=".xlsx,.csv" />
      <div class="resume-upload-desc">支持Excel三列：一级分类,字段名,字段值</div>
      <div class="resume-upload-success" style="display:none"></div>
    </div>
  `;
  mask.querySelector('.resume-upload-close').onclick = () => mask.remove();
  
  // 确保弹窗显示在卡片之上，不被遮挡
  const modal = mask.querySelector('.resume-upload-modal');
  modal.style.zIndex = '1000001'; // 比卡片的z-index更高

  // 监听文件上传
  const fileInput = mask.querySelector('input[type="file"]');
  const successDiv = mask.querySelector('.resume-upload-success');
  fileInput.onchange = function(e) {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = function(evt) {
      try {
        let rows;
        if (file.name.endsWith('.csv')) {
          const text = evt.target.result;
          rows = text.split(/\r?\n/).filter(Boolean).map(line => line.split(','));
        } else {
          const data = new Uint8Array(evt.target.result);
          const workbook = window.XLSX.read(data, { type: 'array' });
          const sheet = workbook.Sheets[workbook.SheetNames[0]];
          rows = window.XLSX.utils.sheet_to_json(sheet, { header: 1 });
        }
        // 跳过表头
        if (rows.length > 0 && rows[0][0] && rows[0][1] && rows[0][2]) rows = rows.slice(1);
        const parsedData = parseGroupedCSVData(rows);
        // 使用chrome.storage保存数据，实现跨页面共享
        ResumeStorage.setResumeData(parsedData).then(success => {
          if (success) {
            successDiv.style.display = '';
            // 统计所有分组下字段总数
            let infoCount = 0;
            Object.values(parsedData.data).forEach(fields => { if (fields && typeof fields === 'object') infoCount += Object.keys(fields).length; });
            successDiv.textContent = `上传成功，已解析${infoCount}条信息！`;
            // 上传成功后立即刷新卡片（保持隐藏状态）
            setTimeout(() => {
              injectDropdowns();
            }, 100);
            // 2秒后自动关闭上传弹窗
            setTimeout(() => { mask.remove(); }, 2000);
          } else {
            alert('数据保存失败，请重试！');
          }
        });
      } catch (err) {
        alert('文件解析失败，请检查格式！');
      }
    };
    if (file.name.endsWith('.csv')) {
      reader.readAsText(file, 'utf-8');
    } else {
      reader.readAsArrayBuffer(file);
    }
  };
  document.body.appendChild(mask);
}

// 通用赋值函数，兼容React/Vue等受控组件
function setNativeValue(element, value) {
  const valueSetter = Object.getOwnPropertyDescriptor(element.__proto__, 'value')?.set;
  const prototype = Object.getPrototypeOf(element);
  const prototypeValueSetter = Object.getOwnPropertyDescriptor(prototype, 'value')?.set;
  if (prototypeValueSetter && valueSetter !== prototypeValueSetter) {
    prototypeValueSetter.call(element, value);
  } else if (valueSetter) {
    valueSetter.call(element, value);
  } else {
    element.value = value;
  }
  element.dispatchEvent(new Event('input', { bubbles: true }));
  element.dispatchEvent(new Event('change', { bubbles: true }));
  element.dispatchEvent(new Event('blur', { bubbles: true }));
}

// 时间下拉框处理函数
const DatePickerHelper = {
  // 识别时间下拉框
  isDatePicker(element) {
    if (!element) return false;
    
    // 检查是否是日期选择器相关的元素
    const datePickerKeywords = [
      'datepicker', 'date-picker', 'date_picker', 'calendar',
      'ant-calendar', 'ant-date', 'el-date', 'v-date', 'mui-date',
      'datepicker-input', 'date-input', 'calendar-input'
    ];
    
    const className = element.className || '';
    const id = element.id || '';
    const name = element.name || '';
    const placeholder = element.placeholder || '';
    
    const allText = (className + ' ' + id + ' ' + name + ' ' + placeholder).toLowerCase();
    
    // 检查是否包含日期选择器关键词
    if (datePickerKeywords.some(keyword => allText.includes(keyword))) {
      return true;
    }
    
    // 检查是否是日期输入框
    if (element.type === 'date' || element.type === 'datetime-local') {
      return true;
    }
    
    // 检查是否有日期选择器相关的属性
    if (element.getAttribute('data-datepicker') || 
        element.getAttribute('data-calendar') ||
        element.getAttribute('role') === 'datepicker') {
      return true;
    }
    
    return false;
  },

  // 查找日期选择器组件
  findDatePicker(element) {
    if (!element) return null;
    
    // 如果当前元素就是日期选择器
    if (this.isDatePicker(element)) {
      return element;
    }
    
    // 查找父级元素中的日期选择器
    let parent = element.parentElement;
    while (parent) {
      if (this.isDatePicker(parent)) {
        return parent;
      }
      parent = parent.parentElement;
    }
    
    // 查找子元素中的日期选择器
    const datePicker = element.querySelector('input[type="date"], input[data-datepicker], .datepicker, .calendar, .ant-calendar-input, .el-date-picker, .v-date-picker');
    if (datePicker) {
      return datePicker;
    }
    
    return null;
  },

  // 触发日期选择器
  triggerDatePicker(element, value) {
    if (!element) return false;
    
    console.log('🎯 尝试触发日期选择器:', element);
    
    // 1. 尝试直接设置值
    try {
      setNativeValue(element, value);
      console.log('✅ 直接设置值成功:', value);
      return true;
    } catch (e) {
      console.log('❌ 直接设置值失败:', e);
    }
    
    // 2. 尝试触发点击事件打开日期选择器
    try {
      element.click();
      console.log('✅ 触发点击事件成功');
      
      // 等待日期选择器打开后设置值
      setTimeout(() => {
        this.setDatePickerValue(element, value);
      }, 100);
      
      return true;
    } catch (e) {
      console.log('❌ 触发点击事件失败:', e);
    }
    
    // 3. 尝试触发focus事件
    try {
      element.focus();
      element.dispatchEvent(new Event('focus', { bubbles: true }));
      console.log('✅ 触发focus事件成功');
      
      setTimeout(() => {
        this.setDatePickerValue(element, value);
      }, 100);
      
      return true;
    } catch (e) {
      console.log('❌ 触发focus事件失败:', e);
    }
    
    return false;
  },

  // 设置日期选择器的值
  setDatePickerValue(element, value) {
    if (!element) return false;
    
    console.log('🎯 设置日期选择器值:', element, value);
    
    // 1. 尝试直接设置value属性
    try {
      element.value = value;
      console.log('✅ 设置value属性成功');
    } catch (e) {
      console.log('❌ 设置value属性失败:', e);
    }
    
    // 2. 触发input事件
    try {
      element.dispatchEvent(new Event('input', { bubbles: true }));
      console.log('✅ 触发input事件成功');
    } catch (e) {
      console.log('❌ 触发input事件失败:', e);
    }
    
    // 3. 触发change事件
    try {
      element.dispatchEvent(new Event('change', { bubbles: true }));
      console.log('✅ 触发change事件成功');
    } catch (e) {
      console.log('❌ 触发change事件失败:', e);
    }
    
    // 4. 尝试查找并设置隐藏的日期选择器
    const hiddenInput = element.querySelector('input[type="hidden"]');
    if (hiddenInput) {
      try {
        hiddenInput.value = value;
        hiddenInput.dispatchEvent(new Event('change', { bubbles: true }));
        console.log('✅ 设置隐藏输入框成功');
      } catch (e) {
        console.log('❌ 设置隐藏输入框失败:', e);
      }
    }
    
    // 5. 尝试设置日期选择器的内部值
    const datePicker = this.findDatePicker(element);
    if (datePicker && datePicker !== element) {
      try {
        datePicker.value = value;
        datePicker.dispatchEvent(new Event('input', { bubbles: true }));
        datePicker.dispatchEvent(new Event('change', { bubbles: true }));
        console.log('✅ 设置日期选择器内部值成功');
      } catch (e) {
        console.log('❌ 设置日期选择器内部值失败:', e);
      }
    }
    
    return true;
  },

  // 智能填充日期选择器
  smartFillDatePicker(element, value) {
    if (!element || !value) return false;
    
    console.log('🎯 智能填充日期选择器:', element, value);
    
    // 1. 查找日期选择器
    const datePicker = this.findDatePicker(element) || element;
    if (!datePicker) {
      console.log('❌ 未找到日期选择器');
      return false;
    }
    
    // 2. 处理时间值
    let finalValue = value;
    if (TimeHelper.isTimeInput(datePicker)) {
      finalValue = TimeHelper.getSmartTimeComponent(datePicker, value);
      console.log('⏰ 时间值处理结果:', value, '->', finalValue);
    }
    
    // 3. 触发日期选择器
    const success = this.triggerDatePicker(datePicker, finalValue);
    
    if (success) {
      console.log('✅ 日期选择器填充成功');
    } else {
      console.log('❌ 日期选择器填充失败');
    }
    
    return success;
  }
};

// 时间智能识别和填充功能
const TimeHelper = {
  // 识别时间输入框
  isTimeInput(element) {
    if (!element) return false;
    
    // 检查input类型
    if (element.type === 'date' || element.type === 'time' || element.type === 'datetime-local') {
      return true;
    }
    
    // 检查class名称中的时间关键词（支持UI框架）
    const className = element.className || '';
    const timeClassKeywords = [
      'calendar', 'date', 'time', 'datetime', 'picker',
      'ant-calendar', 'ant-date', 'ant-time', 'ant-datetime',
      'el-date', 'el-time', 'el-datetime',
      'v-date', 'v-time', 'v-datetime',
      'mui-date', 'mui-time', 'mui-datetime'
    ];
    
    if (timeClassKeywords.some(keyword => className.toLowerCase().includes(keyword.toLowerCase()))) {
      return true;
    }
    
    // 检查placeholder和label中的时间关键词
    const timeKeywords = ['时间', '日期', 'date', 'time', '生日', '出生', '入职', '离职', '开始', '结束', '到期', '毕业', '入学', '工作', '实习', '项目'];
    const placeholder = element.placeholder || '';
    const label = this.findLabel(element) || '';
    const ariaLabel = element.getAttribute('aria-label') || '';
    const title = element.title || '';
    
    const text = (placeholder + ' ' + label + ' ' + ariaLabel + ' ' + title).toLowerCase();
    return timeKeywords.some(keyword => text.includes(keyword.toLowerCase()));
  },
  
  // 查找关联的label标签
  findLabel(element) {
    // 通过for属性查找
    if (element.id) {
      const label = document.querySelector(`label[for="${element.id}"]`);
      if (label) return label.textContent;
    }
    
    // 查找父级label
    let parent = element.parentElement;
    while (parent) {
      if (parent.tagName === 'LABEL') {
        return parent.textContent;
      }
      parent = parent.parentElement;
    }
    
    return '';
  },

  // 智能识别时间格式要求
  detectTimeFormat(element) {
    if (!element) return 'YYYY-MM-DD'; // 默认格式
    
    // 1. 根据input类型判断
    switch (element.type) {
      case 'date':
        return 'YYYY-MM-DD';
      case 'time':
        return 'HH:MM';
      case 'datetime-local':
        return 'YYYY-MM-DDTHH:MM';
      case 'month':
        return 'YYYY-MM';
    }
    
    // 2. 根据maxlength判断
    const maxLength = element.maxLength;
    if (maxLength) {
      switch (maxLength) {
        case 4: return 'YYYY'; // 年份
        case 7: return 'YYYY-MM'; // 年月
        case 10: return 'YYYY-MM-DD'; // 日期
        case 16: return 'YYYY-MM-DD HH:MM'; // 日期时间
        case 19: return 'YYYY-MM-DD HH:MM:SS'; // 完整时间
      }
    }
    
    // 3. 根据placeholder判断
    const placeholder = element.placeholder || '';
    if (placeholder) {
      // 匹配常见的placeholder格式
      if (placeholder.includes('YYYY-MM-DD') || placeholder.includes('yyyy-mm-dd')) {
        return 'YYYY-MM-DD';
      }
      if (placeholder.includes('YYYY-MM') || placeholder.includes('yyyy-mm')) {
        return 'YYYY-MM';
      }
      if (placeholder.includes('YYYY') || placeholder.includes('yyyy')) {
        return 'YYYY';
      }
      if (placeholder.includes('HH:MM') || placeholder.includes('hh:mm')) {
        return 'HH:MM';
      }
      if (placeholder.includes('HH:MM:SS') || placeholder.includes('hh:mm:ss')) {
        return 'HH:MM:SS';
      }
      
      // Ant Design等UI框架的格式提示
      if (placeholder.includes('"yyyy-mm-dd"') || placeholder.includes('"YYYY-MM-DD"')) {
        return 'YYYY-MM-DD';
      }
      if (placeholder.includes('"yyyy-mm"') || placeholder.includes('"YYYY-MM"')) {
        return 'YYYY-MM';
      }
      if (placeholder.includes('"yyyy"') || placeholder.includes('"YYYY"')) {
        return 'YYYY';
      }
      if (placeholder.includes('"hh:mm"') || placeholder.includes('"HH:MM"')) {
        return 'HH:MM';
      }
      
      // 中文格式匹配
      if (placeholder.includes('年') && placeholder.includes('月') && placeholder.includes('日')) {
        return 'YYYY年MM月DD日';
      }
      if (placeholder.includes('年') && placeholder.includes('月') && !placeholder.includes('日')) {
        return 'YYYY年MM月';
      }
      if (placeholder.includes('年') && !placeholder.includes('月')) {
        return 'YYYY年';
      }
    }
    
    // 4. 根据pattern属性判断
    const pattern = element.pattern || '';
    if (pattern) {
      if (pattern.includes('\\d{4}-\\d{2}-\\d{2}')) {
        return 'YYYY-MM-DD';
      }
      if (pattern.includes('\\d{4}-\\d{2}')) {
        return 'YYYY-MM';
      }
      if (pattern.includes('\\d{4}')) {
        return 'YYYY';
      }
      if (pattern.includes('\\d{2}:\\d{2}:\\d{2}')) {
        return 'HH:MM:SS';
      }
      if (pattern.includes('\\d{2}:\\d{2}')) {
        return 'HH:MM';
      }
    }
    
    // 5. 根据label和aria-label判断
    const label = this.findLabel(element) || '';
    const ariaLabel = element.getAttribute('aria-label') || '';
    const title = element.title || '';
    const allText = (label + ' ' + ariaLabel + ' ' + title).toLowerCase();
    
    // 根据关键词判断格式
    if (allText.includes('年') && allText.includes('月') && allText.includes('日')) {
      return 'YYYY年MM月DD日';
    }
    if (allText.includes('年') && allText.includes('月') && !allText.includes('日')) {
      return 'YYYY年MM月';
    }
    if (allText.includes('年') && !allText.includes('月')) {
      return 'YYYY年';
    }
    if (allText.includes('时间') && allText.includes('秒')) {
      return 'YYYY-MM-DD HH:MM:SS';
    }
    if (allText.includes('时间') && !allText.includes('秒')) {
      return 'YYYY-MM-DD HH:MM';
    }
    if (allText.includes('日期')) {
      return 'YYYY-MM-DD';
    }
    if (allText.includes('月份') || allText.includes('年月')) {
      return 'YYYY-MM';
    }
    if (allText.includes('年份')) {
      return 'YYYY';
    }
    
    // 6. 根据输入框名称判断
    const name = element.name || '';
    const id = element.id || '';
    const className = element.className || '';
    const allNames = (name + ' ' + id + ' ' + className).toLowerCase();
    
    if (allNames.includes('year') || allNames.includes('年份')) {
      return 'YYYY';
    }
    if (allNames.includes('month') || allNames.includes('月份') || allNames.includes('年月')) {
      return 'YYYY-MM';
    }
    if (allNames.includes('date') || allNames.includes('日期')) {
      return 'YYYY-MM-DD';
    }
    if (allNames.includes('time') || allNames.includes('时间')) {
      return 'HH:MM';
    }
    if (allNames.includes('datetime') || allNames.includes('日期时间')) {
      return 'YYYY-MM-DD HH:MM';
    }
    
    // 7. 根据周围文本判断
    const surroundingText = this.getSurroundingText(element);
    if (surroundingText.includes('年') && surroundingText.includes('月') && surroundingText.includes('日')) {
      return 'YYYY年MM月DD日';
    }
    if (surroundingText.includes('年') && surroundingText.includes('月') && !surroundingText.includes('日')) {
      return 'YYYY年MM月';
    }
    
    // 8. 默认根据常见场景判断
    const commonScenarios = {
      'birth': 'YYYY-MM-DD', // 生日
      'graduation': 'YYYY-MM', // 毕业时间
      'enrollment': 'YYYY-MM', // 入学时间
      'employment': 'YYYY-MM', // 入职时间
      'project': 'YYYY-MM-DD', // 项目时间
      'deadline': 'YYYY-MM-DD', // 截止时间
      'start': 'YYYY-MM-DD', // 开始时间
      'end': 'YYYY-MM-DD' // 结束时间
    };
    
    const allTextForScenario = (placeholder + ' ' + label + ' ' + ariaLabel + ' ' + title + ' ' + name + ' ' + id).toLowerCase();
    
    for (const [scenario, format] of Object.entries(commonScenarios)) {
      if (allTextForScenario.includes(scenario)) {
        return format;
      }
    }
    
    // 9. 最终默认格式
    return 'YYYY-MM-DD';
  },

  // 获取输入框周围的文本
  getSurroundingText(element) {
    let text = '';
    
    // 获取父元素的文本
    let parent = element.parentElement;
    for (let i = 0; i < 3 && parent; i++) { // 向上查找3层
      text += ' ' + (parent.textContent || '');
      parent = parent.parentElement;
    }
    
    // 获取前后兄弟元素的文本
    const prevSibling = element.previousElementSibling;
    const nextSibling = element.nextElementSibling;
    
    if (prevSibling) {
      text += ' ' + (prevSibling.textContent || '');
    }
    if (nextSibling) {
      text += ' ' + (nextSibling.textContent || '');
    }
    
    return text.toLowerCase();
  },

  // 获取格式的友好显示文本
  getFormatDisplayText(format) {
    const formatMap = {
      'YYYY': '年份 (2024)',
      'YYYY-MM': '年月 (2024-01)',
      'YYYY-MM-DD': '日期 (2024-01-15)',
      'YYYY-MM-DD HH:MM': '日期时间 (2024-01-15 14:30)',
      'YYYY-MM-DD HH:MM:SS': '完整时间 (2024-01-15 14:30:25)',
      'YYYY-MM-DDTHH:MM': '日期时间T格式 (2024-01-15T14:30)',
      'HH:MM': '时间 (14:30)',
      'HH:MM:SS': '时间秒 (14:30:25)',
      'YYYY年': '年份 (2024年)',
      'YYYY年MM月': '年月 (2024年01月)',
      'YYYY年MM月DD日': '日期 (2024年01月15日)'
    };
    
    return formatMap[format] || format;
  },

  // 从完整日期中提取年月日
  extractDateComponents(value) {
    if (!value) return null;
    
    // 将输入转换为字符串并去除首尾空格
    const inputStr = String(value).trim();
    
    // 解析日期字符串
    let year, month, day;
    
    // 匹配 YYYY-MM-DD 格式
    const dateMatch = inputStr.match(/^(\d{4})-(\d{1,2})-(\d{1,2})/);
    if (dateMatch) {
      [, year, month, day] = dateMatch;
      return {
        year: year,
        month: month.padStart(2, '0'),
        day: day.padStart(2, '0'),
        fullDate: `${year}-${month.padStart(2, '0')}-${day.padStart(2, '0')}`,
        original: value
      };
    }
    
    // 匹配 YYYY/MM/DD 格式
    const slashMatch = inputStr.match(/^(\d{4})\/(\d{1,2})\/(\d{1,2})/);
    if (slashMatch) {
      [, year, month, day] = slashMatch;
      return {
        year: year,
        month: month.padStart(2, '0'),
        day: day.padStart(2, '0'),
        fullDate: `${year}-${month.padStart(2, '0')}-${day.padStart(2, '0')}`,
        original: value
      };
    }
    
    // 匹配 YYYY.MM.DD 格式
    const dotMatch = inputStr.match(/^(\d{4})\.(\d{1,2})\.(\d{1,2})/);
    if (dotMatch) {
      [, year, month, day] = dotMatch;
      return {
        year: year,
        month: month.padStart(2, '0'),
        day: day.padStart(2, '0'),
        fullDate: `${year}-${month.padStart(2, '0')}-${day.padStart(2, '0')}`,
        original: value
      };
    }
    
    // 匹配中文格式 YYYY年MM月DD日
    const chineseMatch = inputStr.match(/^(\d{4})年(\d{1,2})月(\d{1,2})日/);
    if (chineseMatch) {
      [, year, month, day] = chineseMatch;
      return {
        year: year,
        month: month.padStart(2, '0'),
        day: day.padStart(2, '0'),
        fullDate: `${year}-${month.padStart(2, '0')}-${day.padStart(2, '0')}`,
        original: value
      };
    }
    
    // 匹配中文格式 YYYY年MM月
    const chineseMonthMatch = inputStr.match(/^(\d{4})年(\d{1,2})月/);
    if (chineseMonthMatch) {
      [, year, month] = chineseMonthMatch;
      return {
        year: year,
        month: month.padStart(2, '0'),
        day: '01', // 默认日期为01
        fullDate: `${year}-${month.padStart(2, '0')}-01`,
        original: value
      };
    }
    
    // 匹配中文格式 YYYY年
    const chineseYearMatch = inputStr.match(/^(\d{4})年/);
    if (chineseYearMatch) {
      [, year] = chineseYearMatch;
      return {
        year: year,
        month: '01', // 默认月份为01
        day: '01', // 默认日期为01
        fullDate: `${year}-01-01`,
        original: value
      };
    }
    
    // 匹配纯数字格式 YYYYMMDD
    const pureNumberMatch = inputStr.match(/^(\d{4})(\d{2})(\d{2})$/);
    if (pureNumberMatch) {
      [, year, month, day] = pureNumberMatch;
      return {
        year: year,
        month: month,
        day: day,
        fullDate: `${year}-${month}-${day}`,
        original: value
      };
    }
    
    // 匹配年月格式 YYYY-MM
    const yearMonthMatch = inputStr.match(/^(\d{4})-(\d{1,2})$/);
    if (yearMonthMatch) {
      [, year, month] = yearMonthMatch;
      return {
        year: year,
        month: month.padStart(2, '0'),
        day: '01', // 默认日期为01
        fullDate: `${year}-${month.padStart(2, '0')}-01`,
        original: value
      };
    }
    
    // 匹配年份格式 YYYY
    const yearMatch = inputStr.match(/^(\d{4})$/);
    if (yearMatch) {
      [, year] = yearMatch;
      return {
        year: year,
        month: '01', // 默认月份为01
        day: '01', // 默认日期为01
        fullDate: `${year}-01-01`,
        original: value
      };
    }
    
    // 尝试解析为Date对象（处理Excel的日期序列号等）
    let date;
    try {
      // 如果是数字，可能是Excel的日期序列号
      if (!isNaN(inputStr) && inputStr > 1000) {
        // Excel的日期序列号是从1900年1月1日开始的天数
        const excelDate = new Date((parseInt(inputStr) - 25569) * 86400 * 1000);
        if (!isNaN(excelDate.getTime())) {
          date = excelDate;
        }
      } else {
        date = new Date(inputStr);
      }
    } catch (e) {
      date = new Date(inputStr);
    }
    
    if (date && !isNaN(date.getTime())) {
      year = date.getFullYear().toString();
      month = String(date.getMonth() + 1).padStart(2, '0');
      day = String(date.getDate()).padStart(2, '0');
      return {
        year: year,
        month: month,
        day: day,
        fullDate: `${year}-${month}-${day}`,
        original: value
      };
    }
    
    // 如果都不匹配，返回null
    console.log('无法解析日期格式:', value);
    return null;
  },

  // 根据输入框类型智能提取时间组件
  getSmartTimeComponent(element, value) {
    if (!element || !value) return value;
    
    // 提取日期组件
    const components = this.extractDateComponents(value);
    if (!components) return value;
    
    // 检测目标格式
    const targetFormat = this.detectTimeFormat(element);
    
    // 根据目标格式返回相应的组件
    switch (targetFormat) {
      case 'YYYY':
        return components.year;
      case 'YYYY-MM':
        return `${components.year}-${components.month}`;
      case 'YYYY-MM-DD':
        return components.fullDate;
      case 'YYYY年':
        return `${components.year}年`;
      case 'YYYY年MM月':
        return `${components.year}年${components.month}月`;
      case 'YYYY年MM月DD日':
        return `${components.year}年${components.month}月${components.day}日`;
      case 'HH:MM':
      case 'HH:MM:SS':
        // 对于时间字段，尝试提取时间部分
        const timeMatch = value.match(/(\d{1,2}:\d{1,2}(:\d{1,2})?)/);
        return timeMatch ? timeMatch[1] : value;
      case 'YYYY-MM-DD HH:MM':
      case 'YYYY-MM-DD HH:MM:SS':
        // 对于日期时间字段，保持完整格式
        return value;
      default:
        return components.fullDate;
    }
  },
  
  // 智能解析时间值
  parseTimeValue(value) {
    if (!value) return null;
    
    // 尝试解析各种时间格式
    const patterns = [
      // 标准日期格式
      { regex: /^(\d{4})-(\d{1,2})-(\d{1,2})$/, format: 'YYYY-MM-DD' },
      { regex: /^(\d{1,2})\/(\d{1,2})\/(\d{4})$/, format: 'MM/DD/YYYY' },
      { regex: /^(\d{1,2})-(\d{1,2})-(\d{4})$/, format: 'DD-MM-YYYY' },
      
      // 年月格式
      { regex: /^(\d{4})-(\d{1,2})$/, format: 'YYYY-MM' },
      { regex: /^(\d{1,2})\/(\d{4})$/, format: 'MM/YYYY' },
      
      // 年份格式
      { regex: /^(\d{4})$/, format: 'YYYY' },
      
      // 中文日期格式
      { regex: /^(\d{4})年(\d{1,2})月(\d{1,2})日$/, format: 'YYYY年MM月DD日' },
      { regex: /^(\d{4})年(\d{1,2})月$/, format: 'YYYY年MM月' },
      { regex: /^(\d{4})年$/, format: 'YYYY年' },
      { regex: /^(\d{1,2})月(\d{1,2})日(\d{4})年$/, format: 'MM月DD日YYYY年' },
      
      // 时间格式
      { regex: /^(\d{1,2}):(\d{1,2}):(\d{1,2})$/, format: 'HH:MM:SS' },
      { regex: /^(\d{1,2}):(\d{1,2})$/, format: 'HH:MM' },
      
      // 日期时间格式
      { regex: /^(\d{4})-(\d{1,2})-(\d{1,2}) (\d{1,2}):(\d{1,2}):(\d{1,2})$/, format: 'YYYY-MM-DD HH:MM:SS' },
      { regex: /^(\d{4})-(\d{1,2})-(\d{1,2}) (\d{1,2}):(\d{1,2})$/, format: 'YYYY-MM-DD HH:MM' },
      { regex: /^(\d{4})-(\d{1,2})-(\d{1,2})T(\d{1,2}):(\d{1,2})$/, format: 'YYYY-MM-DDTHH:MM' },
      
      // 相对时间
      { regex: /^今天$/, format: 'today' },
      { regex: /^明天$/, format: 'tomorrow' },
      { regex: /^昨天$/, format: 'yesterday' },
      { regex: /^现在$/, format: 'now' },
      
      // 时间戳
      { regex: /^\d{10,13}$/, format: 'timestamp' }
    ];
    
    for (const pattern of patterns) {
      if (pattern.regex.test(value)) {
        return this.formatTimeValue(value, pattern.format);
      }
    }
    
    // 如果都不匹配，尝试直接解析
    const date = new Date(value);
    if (!isNaN(date.getTime())) {
      return this.formatTimeValue(date, 'auto');
    }
    
    return null;
  },
  
  // 格式化时间值
  formatTimeValue(value, format) {
    const now = new Date();
    
    switch (format) {
      case 'today':
        return this.formatDate(now, 'YYYY-MM-DD');
      case 'tomorrow':
        const tomorrow = new Date(now);
        tomorrow.setDate(tomorrow.getDate() + 1);
        return this.formatDate(tomorrow, 'YYYY-MM-DD');
      case 'yesterday':
        const yesterday = new Date(now);
        yesterday.setDate(yesterday.getDate() - 1);
        return this.formatDate(yesterday, 'YYYY-MM-DD');
      case 'now':
        return this.formatDate(now, 'YYYY-MM-DD HH:MM:SS');
      case 'timestamp':
        const timestamp = parseInt(value);
        if (timestamp.toString().length === 10) {
          return this.formatDate(new Date(timestamp * 1000), 'YYYY-MM-DD HH:MM:SS');
        } else {
          return this.formatDate(new Date(timestamp), 'YYYY-MM-DD HH:MM:SS');
        }
      case 'auto':
        return this.formatDate(value, 'YYYY-MM-DD');
      default:
        return value;
    }
  },
  
  // 日期格式化
  formatDate(date, format) {
    const year = date.getFullYear();
    const month = String(date.getMonth() + 1).padStart(2, '0');
    const day = String(date.getDate()).padStart(2, '0');
    const hours = String(date.getHours()).padStart(2, '0');
    const minutes = String(date.getMinutes()).padStart(2, '0');
    const seconds = String(date.getSeconds()).padStart(2, '0');
    
    return format
      .replace('YYYY', year)
      .replace('MM', month)
      .replace('DD', day)
      .replace('HH', hours)
      .replace('mm', minutes)
      .replace('SS', seconds);
  },
  
  // 根据输入框类型智能选择时间格式
  getOptimalTimeFormat(element, value) {
    if (!element) return value;
    
    const parsedValue = this.parseTimeValue(value);
    if (!parsedValue) return value;
    
    // 智能检测目标格式
    const targetFormat = this.detectTimeFormat(element);
    
    // 根据目标格式转换
    switch (targetFormat) {
      case 'YYYY':
        return this.formatDate(new Date(parsedValue), 'YYYY');
      case 'YYYY-MM':
        return this.formatDate(new Date(parsedValue), 'YYYY-MM');
      case 'YYYY-MM-DD':
        return this.formatDate(new Date(parsedValue), 'YYYY-MM-DD');
      case 'YYYY-MM-DD HH:MM':
        return this.formatDate(new Date(parsedValue), 'YYYY-MM-DD HH:MM');
      case 'YYYY-MM-DD HH:MM:SS':
        return this.formatDate(new Date(parsedValue), 'YYYY-MM-DD HH:MM:SS');
      case 'YYYY-MM-DDTHH:MM':
        return this.formatDate(new Date(parsedValue), 'YYYY-MM-DDTHH:MM');
      case 'HH:MM':
        const timeMatch = parsedValue.match(/(\d{1,2}:\d{1,2}(:\d{1,2})?)/);
        return timeMatch ? timeMatch[1] : parsedValue;
      case 'HH:MM:SS':
        const timeMatch2 = parsedValue.match(/(\d{1,2}:\d{1,2}:\d{1,2})/);
        return timeMatch2 ? timeMatch2[1] : parsedValue;
      case 'YYYY年':
        return this.formatDate(new Date(parsedValue), 'YYYY年');
      case 'YYYY年MM月':
        return this.formatDate(new Date(parsedValue), 'YYYY年MM月');
      case 'YYYY年MM月DD日':
        return this.formatDate(new Date(parsedValue), 'YYYY年MM月DD日');
      default:
        return parsedValue;
    }
  }
};

// 右侧悬浮窗全展开卡片式字段选择
function createGlobalSidebarCards(groupedData) {
  // 防止重复创建
  if (isCreatingSidebar) {
    return;
  }
  
  // 只在主窗口中创建，不在iframe中创建
  if (window !== window.top) {
    return;
  }
  
  // 清理可能存在的重复侧边栏
  const existingSidebars = document.querySelectorAll('.resume-global-sidebar');
  if (existingSidebars.length > 0) {
    // 删除所有现有的侧边栏
    existingSidebars.forEach(sidebar => sidebar.remove());
  }
  
  isCreatingSidebar = true;

  const sidebar = document.createElement('div');
  sidebar.className = 'resume-global-sidebar';
  sidebar.style.position = 'fixed';
  sidebar.style.top = '80px';
  sidebar.style.right = '0';
  sidebar.style.width = '320px';
  sidebar.style.minWidth = '320px';
  sidebar.style.background = '#fff';
  sidebar.style.border = '1px solid #bbb';
  sidebar.style.borderRadius = '10px 0 0 10px';
  sidebar.style.boxShadow = '0 2px 12px rgba(0,0,0,0.10)';
  sidebar.style.padding = '16px 12px 12px 12px';
  sidebar.style.zIndex = '1000000';
  sidebar.style.display = 'none'; // 默认隐藏
  sidebar.style.flexDirection = 'column';
  sidebar.style.alignItems = 'stretch';
  sidebar.style.gap = '16px';
  sidebar.style.maxHeight = '80vh';
  sidebar.style.overflowY = 'auto';
  sidebar.style.resize = 'both';
  sidebar.style.overflow = 'auto';
  sidebar.style.minWidth = '320px';
  sidebar.style.minHeight = '100px';
  sidebar.style.width = '320px';
  sidebar.style.height = '';
  sidebar.style.boxSizing = 'border-box';

  const title = document.createElement('div');
  title.className = 'resume-title';
  title.textContent = '老李智能填表助手4.0';
  title.style.fontWeight = 'bold';
  title.style.fontSize = '22px';
  title.style.marginBottom = '8px';
  title.style.cursor = 'default';
  
  sidebar.appendChild(title);
  
  // 保留刷新按钮，以防自动刷新机制失效时手动刷新
  const refreshBtn = document.createElement('div');
  refreshBtn.className = 'resume-refresh-btn';
  refreshBtn.innerHTML = '点我刷新';
  refreshBtn.title = '刷新简历数据';
  refreshBtn.style.background = '#409eff';
  refreshBtn.style.color = '#fff';
  refreshBtn.style.border = 'none';
  refreshBtn.style.borderRadius = '6px';
  refreshBtn.style.padding = '6px 12px';
  refreshBtn.style.fontSize = '12px';
  refreshBtn.style.fontWeight = 'bold';
  refreshBtn.style.cursor = 'pointer';
  refreshBtn.style.transition = 'all 0.2s';
  refreshBtn.style.marginBottom = '12px';
  refreshBtn.style.textAlign = 'center';
  refreshBtn.style.boxShadow = '0 2px 4px rgba(64, 158, 255, 0.3)';
  
  refreshBtn.onmouseover = () => {
    refreshBtn.style.background = '#337ecc';
    refreshBtn.style.transform = 'translateY(-1px)';
    refreshBtn.style.boxShadow = '0 4px 8px rgba(64, 158, 255, 0.4)';
  };
  
  refreshBtn.onmouseout = () => {
    refreshBtn.style.background = '#409eff';
    refreshBtn.style.transform = 'translateY(0)';
    refreshBtn.style.boxShadow = '0 2px 4px rgba(64, 158, 255, 0.3)';
  };
  
  refreshBtn.onclick = async function(e) {
    // 阻止事件冒泡，避免触发拖拽
    e.stopPropagation();
    
    // 添加点击效果
    refreshBtn.style.transform = 'translateY(1px)';
    refreshBtn.style.boxShadow = '0 1px 2px rgba(64, 158, 255, 0.3)';
    
    // 强制刷新数据 - 重新从chrome.storage读取并重建卡片
    const currentData = await ResumeStorage.getResumeData();
    if (currentData) {
      try {
        // 清除现有卡片
        const existingSidebar = document.querySelector('.resume-global-sidebar');
        if (existingSidebar) {
          existingSidebar.remove();
        }
        // 重新创建卡片并保持显示状态
        createGlobalSidebarCards(currentData);
        
        // 确保新创建的卡片是显示的
        const newSidebar = document.querySelector('.resume-global-sidebar');
        if (newSidebar) {
          newSidebar.style.display = 'flex';
        }
      } catch (e) {
        console.error('刷新数据失败:', e);
      }
    }
    
    // 恢复动画
    setTimeout(() => {
      refreshBtn.style.transform = 'translateY(0)';
      refreshBtn.style.boxShadow = '0 2px 4px rgba(64, 158, 255, 0.3)';
    }, 150);
  };
  
  sidebar.appendChild(refreshBtn);

  let currentInput = null;
  document.addEventListener('focusin', e => {
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.getAttribute('contenteditable') === 'true')) {
      // 排除文件输入框，避免影响文件上传功能
      if (e.target.type === 'file') {
        console.log('跳过文件输入框:', e.target);
        return;
      }
      
      currentInput = e.target;
      
      // 调试信息：记录当前输入框
      console.log('当前输入框:', {
        tagName: e.target.tagName,
        type: e.target.type,
        className: e.target.className,
        placeholder: e.target.placeholder,
        name: e.target.name,
        id: e.target.id
      });
      
      // 日期选择器高亮提示
      if (DatePickerHelper.isDatePicker(e.target)) {
        console.log('✅ 检测到日期选择器:', e.target);
        
        // 移除之前的高亮
        document.querySelectorAll('.resume-time-highlight').forEach(el => el.remove());
        
        // 检测时间格式
        const detectedFormat = TimeHelper.detectTimeFormat(e.target);
        const formatText = TimeHelper.getFormatDisplayText(detectedFormat);
        
        console.log('检测到的格式:', detectedFormat, '显示文本:', formatText);
        
        // 创建高亮提示
        const highlight = document.createElement('div');
        highlight.className = 'resume-time-highlight';
        highlight.innerHTML = `📅 日期选择器已识别<br><small>格式: ${formatText}</small>`;
        highlight.style.position = 'fixed';
        highlight.style.top = (e.target.getBoundingClientRect().top - 50) + 'px';
        highlight.style.left = e.target.getBoundingClientRect().left + 'px';
        highlight.style.background = '#67c23a';
        highlight.style.color = '#fff';
        highlight.style.padding = '8px 12px';
        highlight.style.borderRadius = '6px';
        highlight.style.fontSize = '12px';
        highlight.style.fontWeight = 'bold';
        highlight.style.zIndex = '1000001';
        highlight.style.boxShadow = '0 2px 8px rgba(103, 194, 58, 0.3)';
        highlight.style.animation = 'fadeInOut 2s ease-in-out';
        highlight.style.lineHeight = '1.2';
        
        // 添加动画样式
        if (!document.querySelector('#resume-time-styles')) {
          const style = document.createElement('style');
          style.id = 'resume-time-styles';
          style.textContent = `
            @keyframes fadeInOut {
              0% { opacity: 0; transform: translateY(10px); }
              20% { opacity: 1; transform: translateY(0); }
              80% { opacity: 1; transform: translateY(0); }
              100% { opacity: 0; transform: translateY(-10px); }
            }
          `;
          document.head.appendChild(style);
        }
        
        document.body.appendChild(highlight);
        
        // 2秒后自动移除
        setTimeout(() => {
          if (highlight.parentNode) {
            highlight.remove();
          }
        }, 2000);
      } else {
        console.log('❌ 未检测到日期选择器:', e.target);
      }
    }
  });

  // 卡片拖拽移动逻辑 - 除了字段按钮区域外都可以拖拽
  let isDragging = false, dragOffsetX = 0, dragOffsetY = 0;
  
  // 检查点击的元素是否在可拖拽区域
  function isDraggableArea(element) {
    if (!element) return false;
    
    // 如果点击的是字段按钮或其子元素，不允许拖拽
    if (element.closest('.resume-field-btn')) {
      return false;
    }
    
    // 如果点击的是刷新按钮或其子元素，不允许拖拽
    if (element.closest('.resume-refresh-btn')) {
      return false;
    }
    
    // 其他区域都可以拖拽
    return true;
  }
  
  sidebar.onmousedown = function(e) {
    // 检查是否在可拖拽区域
    if (!isDraggableArea(e.target)) {
      return;
    }
    
    isDragging = true;
    dragOffsetX = e.clientX - sidebar.getBoundingClientRect().left;
    dragOffsetY = e.clientY - sidebar.getBoundingClientRect().top;
    sidebar.style.transition = 'none';
    document.body.style.userSelect = 'none';
  };
  
  document.addEventListener('mousemove', function(e) {
    if (!isDragging) return;
    sidebar.style.left = (e.clientX - dragOffsetX) + 'px';
    sidebar.style.top = (e.clientY - dragOffsetY) + 'px';
    sidebar.style.right = 'auto';
    sidebar.style.bottom = 'auto';
    sidebar.style.position = 'fixed';
  });
  
  document.addEventListener('mouseup', function() {
    if (isDragging) {
      isDragging = false;
      sidebar.style.transition = '';
      document.body.style.userSelect = '';
    }
  });

  // 分组卡片 - 按照Excel中的原始顺序创建
  const groupOrder = groupedData.groupOrder || Object.keys(groupedData.data || groupedData);
  const fieldOrder = groupedData.fieldOrder || {};
  
  groupOrder.forEach(group => {
    const fields = groupedData.data ? groupedData.data[group] : groupedData[group];
    if (!fields) return;
    
    const groupCard = document.createElement('div');
    groupCard.style.background = '#f7f9fa';
    groupCard.style.borderRadius = '8px';
    groupCard.style.padding = '10px 8px 8px 8px';
    groupCard.style.marginBottom = '0px';
    groupCard.style.boxShadow = '0 1px 4px rgba(0,0,0,0.04)';
    groupCard.style.display = 'flex';
    groupCard.style.flexDirection = 'column';
    groupCard.style.gap = '8px';

    const groupTitle = document.createElement('div');
    groupTitle.textContent = group;
    groupTitle.style.fontWeight = 'bold';
    groupTitle.style.fontSize = '14px';
    groupTitle.style.marginBottom = '4px';
    groupCard.appendChild(groupTitle);

    const fieldList = document.createElement('div');
    fieldList.style.display = 'flex';
    fieldList.style.flexWrap = 'wrap';
    fieldList.style.gap = '8px';

    // 按照Excel中的字段顺序创建按钮
    const orderedFields = fieldOrder[group] || Object.keys(fields);
    orderedFields.forEach(field => {
      const value = fields[field];
      if (value === undefined) return;
      const fieldBtn = document.createElement('div');
      fieldBtn.className = 'resume-field-btn';
      fieldBtn.textContent = field;
      fieldBtn.title = value;
      fieldBtn.style.background = '#fff';
      fieldBtn.style.border = '1px solid #409eff';
      fieldBtn.style.color = '#409eff';
      fieldBtn.style.borderRadius = '6px';
      fieldBtn.style.padding = '4px 12px';
      fieldBtn.style.fontSize = '13px';
      fieldBtn.style.cursor = 'pointer';
      fieldBtn.style.transition = 'background 0.2s, color 0.2s';
      fieldBtn.onmouseover = () => {
        fieldBtn.style.background = '#409eff';
        fieldBtn.style.color = '#fff';
      };
      fieldBtn.onmouseout = () => {
        fieldBtn.style.background = '#fff';
        fieldBtn.style.color = '#409eff';
      };
      fieldBtn.onclick = function(e) {
        // 阻止事件冒泡，避免触发拖拽
        e.stopPropagation();
        
        // 首先复制字段对应的值到剪贴板
        navigator.clipboard.writeText(value).then(() => {
          // 复制成功提示
          const originalText = fieldBtn.textContent;
          fieldBtn.textContent = '已复制!';
          fieldBtn.style.background = '#21b97a';
          fieldBtn.style.color = '#fff';
          fieldBtn.style.borderColor = '#21b97a';
          
          // 1秒后恢复原样
          setTimeout(() => {
            fieldBtn.textContent = originalText;
            fieldBtn.style.background = '#fff';
            fieldBtn.style.color = '#409eff';
            fieldBtn.style.borderColor = '#409eff';
          }, 1000);
        }).catch(() => {
          // 如果剪贴板API不可用，使用传统方法
          const textArea = document.createElement('textarea');
          textArea.value = value;
          document.body.appendChild(textArea);
          textArea.select();
          document.execCommand('copy');
          document.body.removeChild(textArea);
          
          // 复制成功提示
          const originalText = fieldBtn.textContent;
          fieldBtn.textContent = '已复制!';
          fieldBtn.style.background = '#21b97a';
          fieldBtn.style.color = '#fff';
          fieldBtn.style.borderColor = '#21b97a';
          
          // 1秒后恢复原样
          setTimeout(() => {
            fieldBtn.textContent = originalText;
            fieldBtn.style.background = '#fff';
            fieldBtn.style.color = '#409eff';
            fieldBtn.style.borderColor = '#409eff';
          }, 1000);
        });
        
        // 如果有当前输入框，也填入值
        if (currentInput) {
          console.log('🎯 准备填充到输入框:', currentInput);
          currentInput.focus();
          
          // 检查是否是日期选择器
          if (DatePickerHelper.isDatePicker(currentInput)) {
            console.log('📅 检测到日期选择器，使用智能填充');
            DatePickerHelper.smartFillDatePicker(currentInput, value);
          } else {
            // 智能时间填充
            let finalValue = value;
            if (TimeHelper.isTimeInput(currentInput)) {
              console.log('⏰ 检测到时间输入框，开始智能组件提取');
              // 使用新的智能组件提取功能
              finalValue = TimeHelper.getSmartTimeComponent(currentInput, value);
              console.log('智能组件提取结果:', value, '->', finalValue);
              
              // 显示详细的格式检测信息（调试模式）
              if (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1') {
                const detectedFormat = TimeHelper.detectTimeFormat(currentInput);
                const components = TimeHelper.extractDateComponents(value);
                console.log('时间格式检测详情:', {
                  inputType: currentInput.type,
                  maxLength: currentInput.maxLength,
                  placeholder: currentInput.placeholder,
                  pattern: currentInput.pattern,
                  name: currentInput.name,
                  id: currentInput.id,
                  className: currentInput.className,
                  label: TimeHelper.findLabel(currentInput),
                  ariaLabel: currentInput.getAttribute('aria-label'),
                  title: currentInput.title,
                  detectedFormat: detectedFormat,
                  originalValue: value,
                  extractedComponents: components,
                  finalValue: finalValue
                });
              }
            } else {
              console.log('📝 普通输入框，直接填充值:', value);
            }
            
            // 获取当前光标位置
            const cursorPos = currentInput.selectionStart || 0;
            const currentValue = currentInput.value || '';
            
            console.log('当前输入框状态:', {
              currentValue: currentValue,
              cursorPos: cursorPos,
              finalValue: finalValue
            });
            
            // 在光标位置插入新值
            let newValue, newCursorPos;
            
            if (currentValue.trim()) {
              // 如果当前输入框有值，在光标位置插入新值
              const beforeCursor = currentValue.substring(0, cursorPos);
              const afterCursor = currentValue.substring(cursorPos);
              
              // 判断是否需要添加空格分隔符
              const needsSpaceBefore = beforeCursor.length > 0 && !beforeCursor.endsWith(' ') && !beforeCursor.endsWith('\n');
              const needsSpaceAfter = afterCursor.length > 0 && !afterCursor.startsWith(' ') && !afterCursor.startsWith('\n');
              
              const spaceBefore = needsSpaceBefore ? ' ' : '';
              const spaceAfter = needsSpaceAfter ? ' ' : '';
              
              newValue = beforeCursor + spaceBefore + finalValue + spaceAfter + afterCursor;
              newCursorPos = cursorPos + spaceBefore.length + finalValue.length + spaceAfter.length;
            } else {
              // 如果输入框为空，直接设置值
              newValue = finalValue;
              newCursorPos = finalValue.length;
            }
            
            console.log('填充新值:', {
              newValue: newValue,
              newCursorPos: newCursorPos
            });
            
            setNativeValue(currentInput, newValue);
            
            // 设置光标位置到插入内容的末尾
            setTimeout(() => {
              currentInput.setSelectionRange(newCursorPos, newCursorPos);
              currentInput.focus();
              console.log('✅ 填充完成');
            }, 0);
            
            currentInput.setAttribute('data-resume-locked', '1');
            // 触发一次 ArrowDown，让下拉框展开并保持
            currentInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
          }
        } else {
          console.log('❌ 没有当前输入框，无法填充');
        }
      };
      fieldList.appendChild(fieldBtn);
    });
    groupCard.appendChild(fieldList);
    sidebar.appendChild(groupCard);
  });

  document.body.appendChild(sidebar);
  isCreatingSidebar = false;
}

// 防抖机制，避免频繁调用
let injectDropdownsTimeout = null;

// injectDropdowns重构为只创建右侧悬浮卡片
async function injectDropdowns() {
  // 防抖处理，避免频繁调用
  if (injectDropdownsTimeout) {
    clearTimeout(injectDropdownsTimeout);
  }
  
  injectDropdownsTimeout = setTimeout(async () => {
    let groupedData = await ResumeStorage.getResumeData();
    const sidebar = document.querySelector('.resume-global-sidebar');
    let valid = false;
    let infoCount = 0;
    if (groupedData) {
      try {
        if (groupedData && typeof groupedData === 'object') {
          // 兼容新旧数据结构
          const data = groupedData.data || groupedData;
          if (data && typeof data === 'object') {
            // 统计所有分组下字段总数
            infoCount = Object.values(data).reduce((sum, fields) => sum + (fields && typeof fields === 'object' ? Object.keys(fields).length : 0), 0);
            valid = infoCount > 0;
          }
        }
      } catch (e) { valid = false; }
    }
    if (!valid) {
      if (sidebar) sidebar.remove();
      return;
    }
    createGlobalSidebarCards(groupedData);
  }, 100); // 100ms 防抖延迟
}

// 页面加载时检查存储，如果有有效数据则创建卡片（但不显示）
let isInitialized = false;

async function initializeResumeData() {
  if (isInitialized) return;
  
  // 只在主窗口中初始化
  if (window !== window.top) {
    return;
  }
  
  isInitialized = true;
  
  let groupedData = await ResumeStorage.getResumeData();
  if (groupedData) {
    try {
      if (groupedData && typeof groupedData === 'object') {
        // 兼容新旧数据结构
        const data = groupedData.data || groupedData;
        if (data && typeof data === 'object') {
          // 如果有有效数据，延迟一下再创建卡片（默认隐藏），确保页面加载完成
          setTimeout(() => {
            injectDropdowns();
          }, 500);
        }
      }
    } catch (e) {
      // 如果数据损坏，静默清除
      ResumeStorage.clearResumeData();
    }
  }
}

// 页面加载时初始化（只执行一次）
if (document.readyState === 'loading') {
  window.addEventListener('DOMContentLoaded', initializeResumeData);
} else {
  // 如果页面已经加载完成，直接执行
  initializeResumeData();
}

// 监听chrome.storage变化，实现跨页面数据同步
chrome.storage.onChanged.addListener((changes, namespace) => {
  if (namespace === 'local' && changes.resume_grouped_data) {
    // 数据发生变化时，自动刷新显示
    injectDropdowns();
  }
});

// 兼容弹窗关闭后刷新下拉
setTimeout(() => {
  injectDropdowns();
}, 1000);

// 监听 DOM 变化，自动注入下拉框（优化版本）
let observerTimeout = null;
const observer = new MutationObserver(() => {
  // 防抖处理，避免频繁触发
  if (observerTimeout) {
    clearTimeout(observerTimeout);
  }
  observerTimeout = setTimeout(() => {
    // 只在特定情况下才触发注入
    const hasResumeData = document.querySelector('.resume-global-sidebar') || 
                         document.querySelector('.resume-button-container');
    if (!hasResumeData) {
      injectDropdowns();
    }
  }, 200); // 200ms 防抖延迟
});

// 延迟启动观察器，避免页面加载时的频繁触发
setTimeout(() => {
  observer.observe(document.body, { childList: true, subtree: true });
}, 1000);

// 添加一键隐藏/显示下拉框按钮（矩形悬浮框）（已废弃，保留函数签名避免错误）
function createToggleDropdownButton() {
  // 这个函数现在由createDraggableButtonContainer替代
  return;
}

// 页面加载时清理重复元素
function cleanupDuplicateElements() {
  // 只在主窗口中执行清理
  if (window !== window.top) {
    return;
  }
  
  // 清理重复的按钮容器
  const buttonContainers = document.querySelectorAll('.resume-button-container');
  if (buttonContainers.length > 1) {
    for (let i = 1; i < buttonContainers.length; i++) {
      buttonContainers[i].remove();
    }
  }
  
  // 清理重复的侧边栏
  const sidebars = document.querySelectorAll('.resume-global-sidebar');
  if (sidebars.length > 1) {
    for (let i = 1; i < sidebars.length; i++) {
      sidebars[i].remove();
    }
  }
}

// 页面卸载时重置标志
window.addEventListener('beforeunload', () => {
  buttonContainerCreated = false;
  isCreatingButtonContainer = false;
  isCreatingSidebar = false;
});

// 页面加载完成后清理重复元素
if (document.readyState === 'loading') {
  window.addEventListener('DOMContentLoaded', cleanupDuplicateElements);
} else {
  cleanupDuplicateElements();
}

// 初始化
createDraggableButtonContainer(); 